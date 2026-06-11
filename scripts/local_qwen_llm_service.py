import argparse
import gc
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer


DEFAULT_CACHE_ROOT = r"G:\project\cache"
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_INPUT_TOKENS = 768
MAX_OUTPUT_TOKENS = 64


def configure_cache(cache_root: str) -> None:
    cache_root = os.path.abspath(cache_root)
    paths = {
        "HF_HOME": os.path.join(cache_root, "huggingface"),
        "HUGGINGFACE_HUB_CACHE": os.path.join(cache_root, "huggingface", "hub"),
        "TRANSFORMERS_CACHE": os.path.join(cache_root, "huggingface", "transformers"),
        "TORCH_HOME": os.path.join(cache_root, "torch"),
        "TMP": os.path.join(cache_root, "tmp"),
        "TEMP": os.path.join(cache_root, "tmp"),
    }
    for key, value in paths.items():
        os.environ[key] = value
        os.makedirs(value, exist_ok=True)


class ChatMessage(BaseModel):
    role: str
    content: Any = ""


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    stream: bool = False
    max_tokens: int = Field(default=96, alias="max_tokens")
    temperature: float = 0.2
    top_p: float = 0.9


def normalize_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif "content" in item:
                    parts.append(str(item.get("content", "")))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    return str(content or "")


def build_prompt(tokenizer, messages: List[ChatMessage]) -> str:
    chat_messages: List[Dict[str, str]] = []
    for message in messages:
        content = normalize_content(message.content).strip()
        if not content:
            continue
        role = message.role if message.role in {"system", "user", "assistant"} else "user"
        chat_messages.append({"role": role, "content": content})
    if not chat_messages:
        chat_messages.append({"role": "user", "content": "请用一句话回复。"})
    return tokenizer.apply_chat_template(
        chat_messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def trim_answer(text: str) -> str:
    text = (text or "").strip()
    for marker in ("<|im_end|>", "<|endoftext|>"):
        if marker in text:
            text = text.split(marker, 1)[0].strip()
    return text


def create_app(model_id: str, served_name: str, cache_root: str, device: str) -> FastAPI:
    configure_cache(cache_root)
    app = FastAPI(title="Local Qwen LLM Service")
    generation_lock = threading.Lock()

    try:
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    dtype = torch.float32
    device_map = None
    target_device = "cpu"
    if device == "cuda" and torch.cuda.is_available():
        dtype = torch.float16
        target_device = "cuda"

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        cache_dir=os.environ["HUGGINGFACE_HUB_CACHE"],
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map=device_map,
        cache_dir=os.environ["HUGGINGFACE_HUB_CACHE"],
    )
    if device_map is None:
        model = model.to(target_device)
    model.eval()

    @app.get("/health")
    def health():
        return {
            "ok": True,
            "model": served_name,
            "model_id": model_id,
            "device": target_device,
            "cache_root": os.path.abspath(cache_root),
        }

    @app.get("/v1/models")
    def models():
        return {
            "object": "list",
            "data": [
                {
                    "id": served_name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "local",
                }
            ],
        }

    def generate_text(req: ChatCompletionRequest) -> str:
        inputs = build_inputs(req)
        generation_kwargs = build_generation_kwargs(req, inputs)
        output_ids = generate_locked(generation_kwargs)
        new_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
        return trim_answer(tokenizer.decode(new_ids, skip_special_tokens=True))

    def generate_locked(generation_kwargs: Dict[str, Any]):
        if not generation_lock.acquire(blocking=False):
            raise RuntimeError("local model is busy")
        try:
            with torch.inference_mode():
                return model.generate(**generation_kwargs)
        finally:
            generation_lock.release()
            gc.collect()

    def build_inputs(req: ChatCompletionRequest) -> Dict[str, torch.Tensor]:
        prompt = build_prompt(tokenizer, req.messages)
        encoded = tokenizer(
            prompt,
            return_tensors="pt",
            max_length=MAX_INPUT_TOKENS,
            truncation=True,
        )
        return {key: value.to(model.device) for key, value in encoded.items()}

    def build_generation_kwargs(
        req: ChatCompletionRequest,
        inputs: Dict[str, torch.Tensor],
        streamer: Optional[TextIteratorStreamer] = None,
    ) -> Dict[str, Any]:
        max_new_tokens = max(8, min(int(req.max_tokens or MAX_OUTPUT_TOKENS), MAX_OUTPUT_TOKENS))
        kwargs: Dict[str, Any] = {
            **inputs,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "repetition_penalty": 1.05,
            "pad_token_id": tokenizer.eos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if streamer is not None:
            kwargs["streamer"] = streamer
        return kwargs

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest):
        requested_model = req.model or served_name
        if requested_model != served_name:
            raise HTTPException(status_code=404, detail=f"model not found: {requested_model}")
        created = int(time.time())
        if req.stream:
            def event_stream():
                chunk_id = f"chatcmpl-local-{created}"
                inputs = build_inputs(req)
                text_streamer = TextIteratorStreamer(
                    tokenizer,
                    skip_prompt=True,
                    skip_special_tokens=True,
                    timeout=12.0,
                )
                generation_kwargs = build_generation_kwargs(req, inputs, text_streamer)
                worker_error = {"value": None}

                def run_generate():
                    try:
                        generate_locked(generation_kwargs)
                    except Exception as exc:
                        worker_error["value"] = exc
                        try:
                            text_streamer.on_finalized_text("", stream_end=True)
                        except Exception:
                            pass

                worker = threading.Thread(
                    target=run_generate,
                    daemon=True,
                )
                worker.start()
                sent_any = False
                try:
                    for piece in text_streamer:
                        piece = trim_answer(piece)
                        if not piece:
                            continue
                        sent_any = True
                        payload = {
                            "id": chunk_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": served_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": piece},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                except Exception as exc:
                    worker_error["value"] = worker_error["value"] or exc
                if not sent_any:
                    if worker_error["value"] is not None:
                        gc.collect()
                    empty_payload = {
                        "id": chunk_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": served_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": ""},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(empty_payload, ensure_ascii=False)}\n\n"
                final_payload = {
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": served_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": "stop",
                        }
                    ],
                }
                yield f"data: {json.dumps(final_payload, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        try:
            answer = generate_text(req)
        except (RuntimeError, MemoryError) as exc:
            gc.collect()
            raise HTTPException(status_code=503, detail=f"local model unavailable: {type(exc).__name__}")
        return JSONResponse(
            {
                "id": f"chatcmpl-local-{created}",
                "object": "chat.completion",
                "created": created,
                "model": served_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": answer},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
            }
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--served-name", default="qwen-local-fallback")
    parser.add_argument("--cache-root", default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    app = create_app(args.model_id, args.served_name, args.cache_root, args.device)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
