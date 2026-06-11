from __future__ import annotations

import argparse
import io
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel


class SynthesizeRequest(BaseModel):
    text: str
    mode: Optional[str] = None
    model: Optional[str] = None
    language: Optional[str] = None
    speaker: Optional[str] = None
    instruct: Optional[str] = None
    ref_audio: Optional[str] = None
    ref_text: Optional[str] = None
    max_new_tokens: Optional[int] = None


class Qwen3TTSService:
    def __init__(
        self,
        *,
        qwen_tts_repo_dir: str,
        model_dir: str,
        mode: str,
        device: str,
        dtype: str,
        attn_implementation: str,
        language: str,
        speaker: str,
        instruct: str,
        ref_audio: str,
        ref_text: str,
        max_new_tokens: int,
        non_streaming_mode: bool,
    ) -> None:
        self.qwen_tts_repo_dir = qwen_tts_repo_dir
        self.model_dir = model_dir
        self.mode = mode
        self.device = device
        self.dtype = dtype
        self.attn_implementation = attn_implementation
        self.language = language
        self.speaker = speaker
        self.instruct = instruct
        self.ref_audio = ref_audio
        self.ref_text = ref_text
        self.max_new_tokens = max_new_tokens
        self.non_streaming_mode = non_streaming_mode
        self._model: Any | None = None
        self._voice_clone_prompt: Any | None = None
        self._model_lock = threading.RLock()

    def _torch_dtype(self) -> torch.dtype:
        if self.dtype == "float16":
            return torch.float16
        if self.dtype == "float32":
            return torch.float32
        return torch.bfloat16

    def model(self) -> Any:
        if self._model is not None:
            return self._model
        repo_dir = self.qwen_tts_repo_dir.strip()
        if repo_dir and Path(repo_dir).exists():
            sys.path.insert(0, repo_dir)
        try:
            from qwen_tts import Qwen3TTSModel
        except ImportError as exc:
            raise RuntimeError(
                "qwen_tts is not importable. Set QWEN3_TTS_REPO_DIR to the Qwen3-TTS source "
                "directory or install qwen-tts in this service environment."
            ) from exc

        kwargs: dict[str, Any] = {
            "device_map": self.device,
            "dtype": self._torch_dtype(),
            "attn_implementation": self.attn_implementation,
        }
        t0 = time.perf_counter()
        self._model = Qwen3TTSModel.from_pretrained(self.model_dir, **kwargs)
        print(
            f"loaded qwen3_tts model={self.model_dir} mode={self.mode} "
            f"device={self.device} seconds={time.perf_counter() - t0:.3f}",
            flush=True,
        )
        return self._model

    def _base_gen_kwargs(self, max_new_tokens: Optional[int]) -> dict[str, Any]:
        return {
            "max_new_tokens": int(max_new_tokens or self.max_new_tokens),
            "do_sample": True,
            "top_k": 50,
            "top_p": 1.0,
            "temperature": 0.9,
            "repetition_penalty": 1.05,
        }

    def _voice_clone_prompt_for(self, ref_audio: str, ref_text: str) -> Any:
        if self._voice_clone_prompt is not None:
            return self._voice_clone_prompt
        self._voice_clone_prompt = self.model().create_voice_clone_prompt(
            ref_audio=ref_audio,
            ref_text=ref_text,
            x_vector_only_mode=False,
        )
        return self._voice_clone_prompt

    def synthesize_wav(self, req: SynthesizeRequest) -> tuple[bytes, int, float]:
        text = req.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="text is required")

        mode = (req.mode or self.mode or "custom_voice").strip().lower()
        language = req.language or self.language
        max_new_tokens = req.max_new_tokens or self.max_new_tokens
        t0 = time.perf_counter()

        if req.model and req.model != self.model_dir:
            raise HTTPException(
                status_code=400,
                detail="This local service keeps one Qwen3-TTS model loaded. "
                       "Start another service for a different model.",
            )

        with self._model_lock:
            if mode == "voice_clone":
                ref_audio = (req.ref_audio or self.ref_audio).strip()
                ref_text = (req.ref_text or self.ref_text).strip()
                if not ref_audio or not ref_text:
                    raise HTTPException(
                        status_code=400,
                        detail="voice_clone mode requires ref_audio and ref_text.",
                    )
                prompt = self._voice_clone_prompt_for(ref_audio, ref_text)
                wavs, sr = self.model().generate_voice_clone(
                    text=text,
                    language=language,
                    voice_clone_prompt=prompt,
                    non_streaming_mode=self.non_streaming_mode,
                    **self._base_gen_kwargs(max_new_tokens),
                )
            elif mode == "voice_design":
                instruct = (req.instruct or self.instruct).strip()
                if not instruct:
                    raise HTTPException(status_code=400, detail="voice_design mode requires instruct.")
                wavs, sr = self.model().generate_voice_design(
                    text=text,
                    language=language,
                    instruct=instruct,
                    non_streaming_mode=self.non_streaming_mode,
                    **self._base_gen_kwargs(max_new_tokens),
                )
            elif mode == "custom_voice":
                speaker = (req.speaker or self.speaker).strip()
                if not speaker:
                    raise HTTPException(status_code=400, detail="custom_voice mode requires speaker.")
                wavs, sr = self.model().generate_custom_voice(
                    text=text,
                    language=language,
                    speaker=speaker,
                    instruct=(req.instruct if req.instruct is not None else self.instruct) or None,
                    non_streaming_mode=self.non_streaming_mode,
                    **self._base_gen_kwargs(max_new_tokens),
                )
            else:
                raise HTTPException(status_code=400, detail=f"unsupported mode: {mode}")

        audio = np.asarray(wavs[0], dtype=np.float32)
        buf = io.BytesIO()
        sf.write(buf, audio, int(sr), format="WAV")
        elapsed = time.perf_counter() - t0
        return buf.getvalue(), int(sr), elapsed

    def warmup(self, text: str) -> None:
        if not text.strip():
            return
        try:
            self.synthesize_wav(SynthesizeRequest(text=text))
        except Exception as exc:
            print(f"qwen3_tts warmup failed: {type(exc).__name__}: {exc}", flush=True)


def create_app(service: Qwen3TTSService) -> FastAPI:
    app = FastAPI(title="OpenAvatarChat Local Qwen3-TTS Service")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_dir": service.model_dir,
            "mode": service.mode,
            "device": service.device,
            "loaded": service._model is not None,
        }

    @app.post("/synthesize")
    def synthesize(req: SynthesizeRequest) -> StreamingResponse:
        try:
            wav_bytes, sr, elapsed = service.synthesize_wav(req)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"qwen3_tts synth failed: {type(exc).__name__}: {exc}",
            ) from exc
        print(
            f"synth mode={req.mode or service.mode} chars={len(req.text.strip())} "
            f"sr={sr} seconds={elapsed:.3f}",
            flush=True,
        )
        return StreamingResponse(
            io.BytesIO(wav_bytes),
            media_type="audio/wav",
            headers={"X-Audio-Sample-Rate": str(sr)},
        )

    return app


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def build_service_from_env() -> Qwen3TTSService:
    return Qwen3TTSService(
        qwen_tts_repo_dir=os.environ.get(
            "QWEN3_TTS_REPO_DIR",
            r"G:\project\model\Qwen3-TTS-main\Qwen3-TTS-main",
        ),
        model_dir=os.environ.get("QWEN3_TTS_MODEL_DIR", "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"),
        mode=os.environ.get("QWEN3_TTS_MODE", "custom_voice"),
        device=os.environ.get("QWEN3_TTS_DEVICE", "cuda:0"),
        dtype=os.environ.get("QWEN3_TTS_DTYPE", "bfloat16"),
        attn_implementation=os.environ.get("QWEN3_TTS_ATTN_IMPLEMENTATION", "sdpa"),
        language=os.environ.get("QWEN3_TTS_LANGUAGE", "Chinese"),
        speaker=os.environ.get("QWEN3_TTS_SPEAKER", "Vivian"),
        instruct=os.environ.get("QWEN3_TTS_INSTRUCT", ""),
        ref_audio=os.environ.get("QWEN3_TTS_REF_AUDIO", ""),
        ref_text=os.environ.get("QWEN3_TTS_REF_TEXT", ""),
        max_new_tokens=int(os.environ.get("QWEN3_TTS_MAX_NEW_TOKENS", "512")),
        non_streaming_mode=_env_bool("QWEN3_TTS_NON_STREAMING_MODE", False),
    )


service = build_service_from_env()
app = create_app(service)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local Qwen3-TTS HTTP service.")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "19091")))
    parser.add_argument("--warmup-text", default=os.environ.get("QWEN3_TTS_WARMUP_TEXT", "收到。"))
    parser.add_argument(
        "--blocking-warmup",
        action="store_true",
        default=_env_bool("QWEN3_TTS_BLOCKING_WARMUP", False),
        help="Run warmup before starting HTTP. Default starts HTTP first and warms in background.",
    )
    args = parser.parse_args()

    if args.blocking_warmup:
        service.warmup(args.warmup_text)
    elif args.warmup_text.strip():
        threading.Thread(
            target=service.warmup,
            args=(args.warmup_text,),
            daemon=True,
            name="qwen3-tts-warmup",
        ).start()

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
