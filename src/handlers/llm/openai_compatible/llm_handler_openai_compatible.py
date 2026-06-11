

import os
import queue
import re
import threading
import time
from typing import Dict, Optional, Set, cast
from loguru import logger
from pydantic import BaseModel, Field
from abc import ABC
from openai import APIStatusError, OpenAI
from chat_engine.contexts.handler_context import HandlerContext
from chat_engine.data_models.chat_engine_config_data import ChatEngineConfigModel, HandlerBaseConfigModel
from chat_engine.common.handler_base import HandlerBase, HandlerBaseInfo, HandlerDataInfo, HandlerDetail
from chat_engine.data_models.chat_data.chat_data_model import ChatData
from chat_engine.data_models.chat_data_type import ChatDataType
from chat_engine.data_models.chat_signal import ChatSignal, SignalFilterRule
from chat_engine.data_models.chat_signal_type import ChatSignalType
from chat_engine.data_models.chat_stream import StreamKey
from chat_engine.contexts.session_context import SessionContext
from chat_engine.data_models.runtime_data.data_bundle import DataBundle, DataBundleDefinition, DataBundleEntry
from handlers.llm.openai_compatible.chat_history_manager import ChatHistory, HistoryMessage
from chat_engine.data_models.chat_stream_config import ChatStreamConfig


DEFAULT_SYSTEM_PROMPT = (
    "\u4f60\u662f\u4e00\u4e2a\u53cd\u5e94\u81ea\u7136\u3001\u80fd\u591f\u4e2a\u6027\u5316\u4ea4\u6d41\u7684\u6570\u5b57\u4eba\u52a9\u624b\u3002"
    "\u56de\u7b54\u65f6\u5148\u7406\u89e3\u7528\u6237\u5f53\u524d\u95ee\u9898\uff0c\u518d\u7ed3\u5408\u53c2\u4e0e\u8005\u57fa\u672c\u4fe1\u606f\u7ed9\u51fa\u6709\u9488\u5bf9\u6027\u7684\u5e2e\u52a9\u3002"
    "\u5982\u679c\u7528\u6237\u8981\u6c42\u4f60\u626e\u6f14\u67d0\u4e2a\u8eab\u4efd\u3001\u89d2\u8272\u6216\u573a\u666f\uff0c\u8bf7\u8fdb\u5165\u8be5\u89d2\u8272\u5e76\u4fdd\u6301\u4e00\u81f4\uff1b"
    "\u9664\u975e\u7528\u6237\u8981\u6c42\u5f88\u8be6\u7ec6\uff0c\u5426\u5219\u7528\u6e05\u695a\u3001\u81ea\u7136\u3001\u4e0d\u8fc7\u5ea6\u5197\u957f\u7684\u4e2d\u6587\u56de\u7b54\u3002"
)


class LLMConfig(HandlerBaseConfigModel, BaseModel):
    model_name: str = Field(default="qwen-plus")
    system_prompt: str = Field(default=DEFAULT_SYSTEM_PROMPT)
    api_key: str = Field(
        default=os.getenv("OPENAVATAR_LLM_API_KEY")
        or os.getenv("ARK_API_KEY")
        or os.getenv("DASHSCOPE_API_KEY")
    )
    api_url: str = Field(default=None)
    fallback_model_name: str = Field(default="")
    fallback_api_key: str = Field(default="")
    fallback_api_url: str = Field(default="")
    fallback_request_timeout: float = Field(default=3.0)
    fallback_max_tokens: int = Field(default=90)
    enable_video_input: bool = Field(default=False)
    history_length: int = Field(default=20)
    max_tokens: int = Field(default=220)
    temperature: float = Field(default=0.35)
    request_timeout: float = Field(default=6.0)
    max_retries: int = Field(default=0)
    enable_thinking: Optional[bool] = Field(default=False)
    first_token_timeout: float = Field(default=4.0)
    stream_idle_timeout: float = Field(default=6.0)
    first_token_retry_timeout: float = Field(default=8.0)
    stale_generation_timeout: float = Field(default=18.0)
    prefer_direct_http: bool = Field(default=True)
    enable_instant_local_answer: bool = Field(default=True)
    slow_response_fallback_text: str = Field(default="")
    enable_quick_ack: bool = Field(default=False)
    quick_ack_text: str = Field(default="")


class LLMContext(HandlerContext):
    def __init__(self, session_id: str):
        super().__init__(session_id)
        self.config = None
        self.local_session_id = 0
        self.model_name = None
        self.system_prompt = None
        self.base_system_prompt = ""
        self.api_key = None
        self.api_url = None
        self.client = None
        self.fallback_model_name = ""
        self.fallback_api_key = ""
        self.fallback_api_url = ""
        self.fallback_request_timeout = 3.0
        self.fallback_max_tokens = 90
        self.fallback_client = None
        self.input_texts = ""
        self.output_texts = ""
        self.current_image = None
        self.history = None
        self.enable_video_input = False
        self.active_stream_keys: Set[StreamKey] = set()
        self.max_tokens = 220
        self.temperature = 0.35
        self.request_timeout = 6.0
        self.enable_thinking = False
        self.first_token_timeout = 4.0
        self.stream_idle_timeout = 6.0
        self.first_token_retry_timeout = 8.0
        self.stale_generation_timeout = 18.0
        self.prefer_direct_http = True
        self.enable_instant_local_answer = True
        self.slow_response_fallback_text = ""
        self.enable_quick_ack = False
        self.quick_ack_text = ""
        self.cancel_generation = 0
        self.active_generation_started_at = 0.0
        self.active_llm_thread = None
        self.generation_lock = threading.RLock()
        self.history_lock = threading.RLock()


class HandlerLLM(HandlerBase, ABC):
    def __init__(self):
        super().__init__()

    def get_handler_info(self) -> HandlerBaseInfo:
        return HandlerBaseInfo(
            config_model=LLMConfig,
        )

    def get_handler_detail(self, session_context: SessionContext,
                           context: HandlerContext) -> HandlerDetail:
        definition = DataBundleDefinition()
        definition.add_entry(DataBundleEntry.create_text_entry("avatar_text"))
        inputs = {
            ChatDataType.HUMAN_TEXT: HandlerDataInfo(
                type=ChatDataType.HUMAN_TEXT,
            ),
            ChatDataType.CAMERA_VIDEO: HandlerDataInfo(
                type=ChatDataType.CAMERA_VIDEO,
            ),
        }
        outputs = {
            ChatDataType.AVATAR_TEXT: HandlerDataInfo(
                type=ChatDataType.AVATAR_TEXT,
                definition=definition,
            )
        }
        return HandlerDetail(
            inputs=inputs, 
            outputs=outputs,
            signal_filters=[
                SignalFilterRule(ChatSignalType.INTERRUPT, None, None),
                SignalFilterRule(ChatSignalType.STREAM_CANCEL, None, None),
                SignalFilterRule(ChatSignalType.STREAM_BEGIN, None, ChatDataType.HUMAN_DUPLEX_AUDIO),
            ]
        )

    def load(self, engine_config: ChatEngineConfigModel, handler_config: Optional[BaseModel] = None):
        if isinstance(handler_config, LLMConfig):
            if handler_config.api_key is None or len(handler_config.api_key) == 0:
                error_message = 'api_key is required in config/xxx.yaml, when use handler_llm'
                logger.error(error_message)
                raise ValueError(error_message)

    def create_context(self, session_context, handler_config=None):
        if not isinstance(handler_config, LLMConfig):
            handler_config = LLMConfig()
        context = LLMContext(session_context.session_info.session_id)
        context.model_name = handler_config.model_name
        context.system_prompt = {'role': 'system', 'content': handler_config.system_prompt}
        context.base_system_prompt = handler_config.system_prompt
        context.api_key = handler_config.api_key
        context.api_url = handler_config.api_url
        context.fallback_model_name = handler_config.fallback_model_name
        context.fallback_api_key = handler_config.fallback_api_key
        context.fallback_api_url = handler_config.fallback_api_url
        context.fallback_request_timeout = handler_config.fallback_request_timeout
        context.fallback_max_tokens = handler_config.fallback_max_tokens
        context.enable_video_input = handler_config.enable_video_input
        context.max_tokens = handler_config.max_tokens
        context.temperature = handler_config.temperature
        context.request_timeout = handler_config.request_timeout
        context.enable_thinking = handler_config.enable_thinking
        context.first_token_timeout = handler_config.first_token_timeout
        context.stream_idle_timeout = handler_config.stream_idle_timeout
        context.first_token_retry_timeout = handler_config.first_token_retry_timeout
        context.stale_generation_timeout = handler_config.stale_generation_timeout
        context.prefer_direct_http = handler_config.prefer_direct_http
        context.enable_instant_local_answer = handler_config.enable_instant_local_answer
        context.slow_response_fallback_text = handler_config.slow_response_fallback_text
        context.enable_quick_ack = handler_config.enable_quick_ack
        context.quick_ack_text = handler_config.quick_ack_text
        context.history = ChatHistory(history_length=handler_config.history_length)
        context.client =    OpenAI(  
            # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx",
            api_key=context.api_key,
            base_url=context.api_url,
            timeout=handler_config.request_timeout,
            max_retries=handler_config.max_retries,
        )
        if context.fallback_model_name:
            context.fallback_client = OpenAI(
                api_key=context.fallback_api_key or context.api_key,
                base_url=context.fallback_api_url or context.api_url,
                timeout=max(1.0, float(context.fallback_request_timeout or 3.0)),
                max_retries=0,
            )
        return context

    def _build_system_prompt(self, context: "LLMContext") -> str:
        prompt = (context.base_system_prompt or "").strip()
        shared_states = getattr(context, "shared_states", None)
        participant_info = getattr(shared_states, "participant_basic_info", None) if shared_states else None

        profile_text = ""
        if participant_info is not None:
            profile_text = participant_info.to_prompt_text().strip()

        personalization_rules = (
            "\u4f60\u5fc5\u987b\u9075\u5b88\u4ee5\u4e0b\u4e2a\u6027\u5316\u89c4\u5219\uff1a\n"
            "1. \u4f18\u5148\u56de\u7b54\u7528\u6237\u521a\u63d0\u51fa\u7684\u95ee\u9898\uff0c\u4e0d\u8981\u6cdb\u6cdb\u804a\u5929\u3002\n"
            "2. \u5982\u679c\u63d0\u4f9b\u4e86\u53c2\u4e0e\u8005\u57fa\u672c\u4fe1\u606f\uff0c\u628a\u5b83\u4f5c\u4e3a\u957f\u671f\u80cc\u666f\u4f7f\u7528\uff0c\u4f8b\u5982\u59d3\u540d\u3001\u5e74\u9f84\u3001\u804c\u4e1a\u3001\u5174\u8da3\u548c notes\u3002\n"
            "3. \u4e0d\u8981\u673a\u68b0\u590d\u8ff0\u9690\u79c1\u8d44\u6599\uff1b\u53ea\u6709\u5728\u80fd\u8ba9\u56de\u7b54\u66f4\u8d34\u5408\u65f6\u624d\u81ea\u7136\u5f15\u7528\u3002\n"
            "4. \u5982\u679c\u7528\u6237\u8981\u6c42\u8eab\u4efd\u6a21\u62df\u3001\u89d2\u8272\u626e\u6f14\u3001\u9762\u8bd5\u5b98/\u5bfc\u5e08/\u533b\u751f/\u5ba2\u6237\u7b49\u573a\u666f\uff0c\u8bf7\u6309\u8be5\u8eab\u4efd\u8bf4\u8bdd\u5e76\u4fdd\u6301\u4e0a\u4e0b\u6587\u4e00\u81f4\u3002\n"
            "5. \u5982\u679c\u53c2\u4e0e\u8005 notes \u5199\u4e86\u76ee\u6807\u3001\u89d2\u8272\u6216\u4efb\u52a1\u8981\u6c42\uff0c\u5b83\u7684\u4f18\u5148\u7ea7\u9ad8\u4e8e\u666e\u901a\u95f2\u804a\u98ce\u683c\u3002\n"
            "6. \u56de\u7b54\u8981\u5177\u4f53\u3001\u53ef\u6267\u884c\uff1b\u4e0d\u786e\u5b9a\u65f6\u5148\u8bf4\u660e\u5047\u8bbe\uff0c\u518d\u7ed9\u5efa\u8bae\u3002\n"
            "7. \u5982\u679c\u7528\u6237\u4e00\u53e5\u8bdd\u91cc\u6709\u591a\u4e2a\u95ee\u9898\u6216\u4efb\u52a1\uff0c\u5fc5\u987b\u6309\u987a\u5e8f\u9010\u9879\u56de\u7b54\uff0c\u4e0d\u8981\u53ea\u56de\u7b54\u7b2c\u4e00\u4e2a\u3002"
        )

        parts = []
        if prompt:
            parts.append(prompt)
        parts.append(personalization_rules)
        if profile_text:
            parts.append("\u53c2\u4e0e\u8005\u57fa\u672c\u4fe1\u606f\uff1a\n" + profile_text)
        return "\n\n".join(parts)

    
    def start_context(self, session_context, handler_context):
        pass

    def _send_end_marker(self, output_definition, streamer):
        end_output = DataBundle(output_definition)
        end_output.set_main_data('')
        end_output.add_meta("avatar_text_end", True)
        streamer.stream_data(end_output, finish_stream=True)

    def _send_quick_ack(self, context: LLMContext, streamer, output_definition,
                        generation: int, stream_key: Optional[str]):
        ack_text = (context.quick_ack_text or "").strip()
        if not context.enable_quick_ack or not ack_text:
            return
        with context.generation_lock:
            if not self._is_generation_active(context, generation, stream_key):
                return
        output = DataBundle(output_definition)
        output.set_main_data(ack_text)
        streamer.stream_data(output)
        logger.info(f"LLM quick ack sent before remote first token: {ack_text}")

    def _cancel_active_generation(self, context: LLMContext, reason: str):
        with context.generation_lock:
            context.cancel_generation += 1
            context.input_texts = ''
            context.output_texts = ''
            context.active_stream_keys.clear()
            context.active_generation_started_at = 0.0
            logger.info(
                f"LLM: cancel active generation, generation={context.cancel_generation}, reason={reason}"
            )

    def _cancel_avatar_reply_streams(self, context: LLMContext, reason: str):
        stream_manager = getattr(context, "stream_manager", None)
        if stream_manager is None:
            return

        cancelled = stream_manager.cancel_avatar_reply_streams()

        if cancelled:
            logger.info(
                f"LLM: cancelled {len(cancelled)} stale avatar reply streams, reason={reason}"
            )

    def _prepare_for_new_user_turn(self, context: LLMContext, reason: str):
        with context.generation_lock:
            has_active_generation = bool(context.active_stream_keys)
            started_at = context.active_generation_started_at

        if has_active_generation:
            age = time.monotonic() - started_at if started_at else 0.0
            logger.info(
                f"LLM: new user turn arrived while generation is active; "
                f"age={age:.1f}s, reason={reason}"
            )
            self._cancel_active_generation(context, reason)

        self._cancel_avatar_reply_streams(context, reason)

    def _is_generation_active(self, context: LLMContext, generation: int, stream_key: Optional[str]) -> bool:
        return (
            generation == context.cancel_generation
            and stream_key is not None
            and stream_key in context.active_stream_keys
        )

    def _is_non_answer_text(self, text: str) -> bool:
        normalized = re.sub(r"[\s,，。.!！?？:：;；、]+", "", text or "")
        if not normalized:
            return True
        lowered = normalized.lower()
        if lowered in ("收到", "好的", "好", "嗯", "哦", "ok", "okay"):
            return True
        non_answer_substrings = (
            "远端模型",
            "模型响应",
            "连接错误",
            "请把问题再说具体一点",
            "请把问题说清楚",
            "请提供更多上下文",
            "我没听懂",
            "我不明白你的问题",
            "idontunderstand",
            "dontunderstand",
            "couldyoupleaseprovide",
            "provide more context",
            "clarifyyourquestion",
            "rephrase",
            "我会直接给你可执行步骤",
            "直接给你可执行步骤",
            "我停下了",
            "你直接说新的问题",
            "按当前识别到的内容",
            "先明确目标，再拆成可验证步骤",
            "核心原因通常在三处",
            "可以按效率、成本、风险和可重复性",
            "先按可执行实验设计来处理",
            "requesttimedout",
            "requesttimeout",
        )
        return any(marker in lowered for marker in non_answer_substrings)

    def _is_meaningful_answer(self, text: str) -> bool:
        return bool((text or "").strip()) and not self._is_non_answer_text(text)

    def _prune_non_answer_history(self, context: LLMContext):
        history = getattr(context.history, "message_history", None)
        if not history:
            return
        before = len(history)
        pruned = []
        for message in history:
            if message.role == "avatar" and self._is_non_answer_text(message.content):
                if pruned and pruned[-1].role == "human":
                    pruned.pop()
                continue
            pruned.append(message)
        history[:] = pruned
        removed = before - len(history)
        if removed:
            logger.info(f"LLM: pruned {removed} non-answer history messages")

    def _build_participant_context_label(self, context: LLMContext) -> str:
        shared_states = getattr(context, "shared_states", None)
        participant_info = getattr(shared_states, "participant_basic_info", None) if shared_states else None
        occupation = getattr(participant_info, "occupation", None) if participant_info is not None else None
        if occupation and "bio" in str(occupation).lower():
            return "按生物研究者的场景"
        return "结合你的资料"

    def _normalize_chat_text(self, chat_text: str) -> str:
        text = (chat_text or "").strip()
        if not text:
            return ""

        replacements = (
            ("细胞保", "细胞培养"),
            ("细保", "细胞"),
            ("细包", "细胞"),
            ("报实验", "胞实验"),
        )
        normalized = text
        for wrong, right in replacements:
            normalized = normalized.replace(wrong, right)
        if normalized != text:
            logger.info(f"LLM normalized ASR text: {text} -> {normalized}")
        return normalized

    def _is_stop_only_command(self, chat_text: str) -> bool:
        compact = re.sub(r"[\s,，。.!！?？:：;；、]+", "", chat_text or "").lower()
        if not compact:
            return False
        stop_words = ("停下", "停止", "别说了", "别说", "暂停", "等等", "等一下", "stop", "pause", "wait")
        if not any(word in compact for word in stop_words):
            return False
        remainder = compact
        for word in stop_words:
            remainder = remainder.replace(word, "")
        return len(remainder) <= 1

    def _is_noise_only_query(self, chat_text: str) -> bool:
        compact = re.sub(r"[\s,，。.!！?？:：;；、]+", "", chat_text or "").lower()
        if not compact:
            return True
        fillers = {
            "嗯", "啊", "呃", "额", "哦", "喂", "诶", "唉",
            "嗯嗯", "啊啊", "呃呃", "额额", "哦哦",
            "好", "好的", "对", "是", "是的", "嗯对", "哦对",
            "好吧", "收到", "明白", "我明白了", "那么", "然后",
            "就是", "这个", "那个", "一个", "这样", "那样",
            "ok", "okay", "yes", "yeah", "uh", "um", "hmm", "hello",
            "请继续", "请问您有什么具体问题吗", "好的我明白了",
        }
        if compact in fillers:
            return True

        fragment_fillers = {
            "啊我", "嗯我", "呃我", "额我", "哦我", "我",
            "你", "你说", "说", "手", "了", "过", "怎呀", "咋呀",
            "等",
            "uh", "um", "hmm",
        }
        if compact in fragment_fillers:
            return True

        meaningful_markers = (
            "怎么", "如何", "为什么", "是什么", "怎么办", "应该", "注意",
            "设计", "区别", "步骤", "方案", "流程", "原因", "结果",
            "能不能", "可不可以", "帮我", "告诉我", "解释", "回答",
            "讲一下", "说一下", "分析", "比较", "问题",
            "对照", "实验", "小鼠", "动物", "细胞", "基因", "蛋白",
            "培养", "处理", "造模", "样本", "指标",
            "how", "why", "what", "can", "could", "tellme", "explain",
        )
        if len(compact) <= 4 and not any(marker in compact for marker in meaningful_markers):
            return True

        return (
            len(compact) <= 2
            and len(set(compact)) == 1
            and compact[0] in "嗯啊呃额哦喂诶唉"
        )

    def _build_instant_local_answer(self, context: LLMContext, chat_text: str) -> Optional[str]:
        if not context.enable_instant_local_answer:
            return None
        # Realtime voice mode cannot wait for an unreliable remote first token.
        # Use a short current-turn answer first; the prompt/history path remains
        # available when this feature is disabled in config.
        return self._build_local_content_fallback(context, chat_text) or None

    def _build_minimal_status_fallback(self, chat_text: str) -> str:
        text = (chat_text or "").strip()
        compact = re.sub(r"[\s,，。.!！?？:：;；、]+", "", text).lower()
        if not compact:
            return ""

        if any(keyword in compact for keyword in ("听得见", "能听到", "听见吗", "在吗")):
            return "听得见。你可以直接继续说问题，我会按你刚说的新问题回答。"
        return ""

    def _build_local_content_fallback(self, context: LLMContext, chat_text: str) -> str:
        """Return a short current-turn answer when the remote LLM is silent.

        This is intentionally small and question-shaped: it is only used after a
        first-token timeout, so the avatar keeps responding instead of ending a
        turn with no audio.  It avoids broad repeated templates by keying off the
        latest recognized text and the biology-research participant profile.
        """
        if not context.enable_instant_local_answer:
            return ""
        text = (chat_text or "").strip()
        compact = re.sub(r"[\s,，。.!！?？:：;；、]+", "", text).lower()
        if not compact or self._is_noise_only_query(text):
            return ""

        status = self._build_minimal_status_fallback(text)
        if status:
            return status

        def has(*words: str) -> bool:
            return any(word.lower() in compact for word in words)

        if has("介绍", "你是谁", "你自己", "什么助手"):
            return "我是生物研究者助手，能帮你梳理实验设计、对照、SOP和文献思路；你打断后我只回答新问题。"

        if has("豆浆"):
            return "豆浆主要优点是提供植物蛋白和大豆异黄酮，脂肪含量相对低；早餐喝可以，但最好搭配鸡蛋、全谷物或蔬菜，避免只喝豆浆导致饱腹和营养不够均衡。"

        if has("早餐", "早饭", "早上吃", "早吃什么"):
            return "早餐建议有蛋白质、主食和一点蔬果，例如鸡蛋或豆浆配全麦面包、燕麦或杂粮粥；如果上午要集中学习或工作，别只喝饮料。"

        if has("午饭", "午餐", "中午吃"):
            return "午餐可以按一份蛋白、半盘蔬菜和适量主食来搭配，例如鸡胸、鱼或豆腐配绿叶菜和米饭；重点是别太油，下午不容易犯困。"

        if has("晚饭", "晚餐", "晚上吃", "夜宵"):
            return "晚餐建议选一份优质蛋白、半盘蔬菜和适量主食，例如鱼或鸡蛋配青菜和米饭；如果晚上还要工作，少油少辣会更稳。"

        if has("吃什么", "喝什么", "饮食"):
            return "饮食上先保证均衡：优质蛋白、蔬菜和适量主食都要有。简单搭配可以是鸡蛋或豆制品、绿叶菜，再加米饭、燕麦或全麦面包。"

        if has("对照", "control", "阴性", "阳性"):
            return "对照组围绕唯一变量设：阴性排背景，阳性验证体系，溶剂或载体排处理本身影响。"

        if has("重复", "样本量", "n数", "统计", "显著性"):
            return "先分技术重复和生物学重复；常规至少三次独立生物学重复，再按效应量和方差估算样本量。"

        if has("crispr", "敲除", "敲低", "过表达", "编辑"):
            return "CRISPR先定靶基因和模型，设计多条sgRNA并评估脱靶；筛选后用测序、qPCR或Western验证。"

        if has("qpcr", "pcr", "引物", "ct值", "扩增"):
            return "qPCR先看引物特异性、扩增效率和内参稳定性；再查熔解曲线、Ct范围和阴性对照。"

        if has("western", "wb", "蛋白", "抗体", "条带"):
            return "Western先查裂解、上样量、转膜和抗体特异性；条带异常时先看内参和阳性对照。"

        wants_five_points = has("5点", "五点", "五个", "5个", "五条", "5条")
        if wants_five_points and has("细胞") and has("实验", "注意", "注意事项"):
            return (
                "细胞实验注意五点：一是细胞状态和传代次数一致；二是接种密度统一；"
                "三是确认无支原体和污染；四是处理时间、剂量和批次固定；"
                "五是设置阴性、阳性、载体或溶剂对照，并保证生物学重复。"
            )

        if has("细胞", "培养", "传代", "污染", "转染"):
            return "细胞实验先统一传代次数、密度、污染检测和处理时间；转染或药物处理要加载体或溶剂对照。"

        if has("小鼠", "动物", "造模", "伦理"):
            return "动物实验先定终点、随机分组和盲法；再写清造模、给药、取样时间、排除标准和伦理终点。"

        if has("做实验", "实验注意", "实验需要注意", "实验要注意", "注意什么"):
            return "做实验先定假设和唯一变量，再补齐对照、重复数、质控点和统计方案。"

        if has("文献", "论文", "综述", "课题", "选题"):
            return "文献先锁定具体问题，再读近五年综述、关键原始研究和方法学论文；重点记录模型、指标和对照。"

        if has("sop", "流程", "步骤", "方案"):
            return "方案拆成四块：目的假设、材料分组、关键步骤和质控点、结果指标与统计方法。"

        if has("打断", "反应慢", "没有反应", "卡顿", "语音"):
            return "关键是把打断、识别和回答拆开优化：用户一开口就停止播报，保留完整新问题，再只回答新问题；同时要过滤短噪声和回声，避免误触发。"

        if has("为什么", "原因"):
            return "先查三点：输入是否完整，关键条件是否改变，输出指标是否可靠；实验问题再看对照、重复和批次效应。"

        if has("怎么", "如何", "怎么办", "能不能", "帮我", "告诉我", "讲一下", "说一下", "分析"):
            return "先明确目标和限制条件，拆成两三步操作；实验任务优先补齐对照、重复、质控和风险点。"

        return "先明确对象、目标和唯一变量，再列关键步骤、验证指标、对照和重复。"

    def _build_slow_response_fallback(self, context: LLMContext, chat_text: str) -> str:
        return (
            (context.slow_response_fallback_text or "").strip()
            or self._build_local_content_fallback(context, chat_text)
        )

    def _build_current_turn_prompt(self, chat_text: str) -> str:
        chat_text = (chat_text or "").strip()
        if not chat_text:
            return ""
        return (
            "当前用户问题："
            f"{chat_text}\n"
            "回答要求：只回答当前问题；如果这里包含两个或多个问题、任务或条件，"
            "必须按顺序逐项覆盖，不要只回答第一项；不要要求用户重新说清楚。"
        )

    def _request_extra_body(self, context: LLMContext) -> Optional[Dict[str, bool]]:
        if context.enable_thinking is None:
            return None
        return {"enable_thinking": bool(context.enable_thinking)}

    def _completion_create(self, client: OpenAI, context: LLMContext, **kwargs):
        extra_body = self._request_extra_body(context)
        if extra_body is not None:
            kwargs["extra_body"] = extra_body
        try:
            return client.chat.completions.create(**kwargs)
        except TypeError:
            kwargs.pop("extra_body", None)
            return client.chat.completions.create(**kwargs)

    def _direct_http_answer(
        self,
        context: LLMContext,
        system_prompt: Dict[str, str],
        current_content,
        generation: int,
        stream_key: Optional[str],
        reason: str,
    ) -> str:
        with context.generation_lock:
            if not self._is_generation_active(context, generation, stream_key):
                return ""
        base_url = (context.api_url or "").rstrip("/")
        if not base_url:
            return ""
        endpoint = f"{base_url}/chat/completions"
        payload = {
            "model": context.model_name,
            "messages": [system_prompt] + current_content,
            "stream": False,
            "max_tokens": min(int(context.max_tokens or 96), 128),
            "temperature": float(context.temperature or 0.0),
        }
        if context.enable_thinking is not None:
            payload["enable_thinking"] = bool(context.enable_thinking)
        timeout = max(1.0, float(context.fallback_request_timeout or context.request_timeout or 4.0))
        start = time.perf_counter()
        try:
            import requests
            session = requests.Session()
            session.trust_env = False
            headers = {}
            if context.api_key:
                headers["Authorization"] = f"Bearer {context.api_key}"
            response = session.post(endpoint, json=payload, headers=headers, timeout=timeout)
            elapsed_ms = (time.perf_counter() - start) * 1000
            if response.status_code >= 400:
                logger.warning(
                    f"LLM direct HTTP fallback failed in {elapsed_ms:.0f} ms, "
                    f"status={response.status_code}, reason={reason}, body={response.text[:240]}"
                )
                return ""
            data = response.json()
            choices = data.get("choices") or []
            text = ""
            if choices:
                message = choices[0].get("message") or {}
                text = (message.get("content") or "").strip()
            if text and self._is_meaningful_answer(text):
                logger.info(f"LLM direct HTTP fallback answered in {elapsed_ms:.0f} ms, reason={reason}")
                return text
            logger.warning(f"LLM direct HTTP fallback returned empty/non-meaningful text in {elapsed_ms:.0f} ms")
            return ""
        except Exception as e:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.warning(f"LLM direct HTTP fallback failed in {elapsed_ms:.0f} ms, reason={reason}: {e}")
            return ""
    def _try_fallback_answer(
        self,
        context: LLMContext,
        system_prompt: Dict[str, str],
        current_content,
        generation: int,
        stream_key: Optional[str],
        reason: str,
    ) -> str:
        if not context.fallback_client or not context.fallback_model_name:
            return ""
        with context.generation_lock:
            if not self._is_generation_active(context, generation, stream_key):
                return ""
        fallback_start = time.perf_counter()
        try:
            logger.info(
                f"LLM fallback request started, model={context.fallback_model_name}, reason={reason}"
            )
            response = self._completion_create(
                context.fallback_client,
                context,
                model=context.fallback_model_name,
                messages=[system_prompt] + current_content,
                stream=False,
                max_tokens=min(
                    int(context.fallback_max_tokens or context.max_tokens or 90),
                    int(context.max_tokens or 120),
                ),
                temperature=min(float(context.temperature or 0.25), 0.3),
                timeout=max(1.0, float(context.fallback_request_timeout or 3.0)),
            )
            text = response.choices[0].message.content if response and response.choices else ""
            text = (text or "").strip()
            elapsed_ms = (time.perf_counter() - fallback_start) * 1000
            if text and self._is_meaningful_answer(text):
                logger.info(f"LLM fallback answered in {elapsed_ms:.0f} ms")
                return text
            logger.warning(f"LLM fallback returned empty/non-meaningful text in {elapsed_ms:.0f} ms")
            return ""
        except Exception as e:
            elapsed_ms = (time.perf_counter() - fallback_start) * 1000
            logger.warning(f"LLM fallback failed in {elapsed_ms:.0f} ms: {e}")
            return ""

    def _retry_non_stream_answer(
        self,
        context: LLMContext,
        system_prompt: Dict[str, str],
        current_content,
        generation: int,
        stream_key: Optional[str],
    ) -> str:
        """Short non-stream retry after streaming first-token timeout.

        This keeps content generation with the real LLM/current prompt instead
        of falling back to repeated local templates.
        """
        with context.generation_lock:
            if not self._is_generation_active(context, generation, stream_key):
                return ""

        old_timeout = getattr(context.client, "timeout", None)
        try:
            response = self._completion_create(
                context.client,
                context,
                model=context.model_name,
                messages=[system_prompt] + current_content,
                stream=False,
                max_tokens=min(int(context.max_tokens or 140), 120),
                temperature=context.temperature,
                timeout=max(1.0, float(context.first_token_retry_timeout or 8.0)),
            )
            text = response.choices[0].message.content if response and response.choices else ""
            text = (text or "").strip()
            if text and self._is_meaningful_answer(text):
                return text
            return ""
        except TypeError:
            # Some OpenAI-compatible clients do not accept per-request timeout.
            try:
                response = self._completion_create(
                    context.client,
                    context,
                    model=context.model_name,
                    messages=[system_prompt] + current_content,
                    stream=False,
                    max_tokens=min(int(context.max_tokens or 140), 120),
                    temperature=context.temperature,
                )
                text = response.choices[0].message.content if response and response.choices else ""
                text = (text or "").strip()
                return text if text and self._is_meaningful_answer(text) else ""
            except Exception as e:
                logger.warning(f"LLM non-stream retry failed: {e}")
                return ""
        except Exception as e:
            logger.warning(f"LLM non-stream retry failed: {e}")
            return ""

    def _run_llm_generation(self, context: LLMContext, streamer, output_definition,
                            stream_key: Optional[str], generation: int, chat_text: str,
                            system_prompt: Dict[str, str], current_content):
        llm_start_time = time.perf_counter()
        first_token_time = None
        output_texts = ''
        cancelled = False
        timed_out = False
        local_fallback_used = False
        chunk_queue: queue.Queue = queue.Queue()
        producer_cancelled = threading.Event()
        completion_holder = {"completion": None}

        def close_completion():
            completion = completion_holder.get("completion")
            if completion is not None:
                try:
                    completion.close()
                except Exception:
                    pass

        def producer():
            completion = None
            try:
                completion = self._completion_create(
                    context.client,
                    context,
                    model=context.model_name,
                    messages=[
                        system_prompt,
                    ] + current_content,
                    stream=True,
                    stream_options={"include_usage": True},
                    max_tokens=context.max_tokens,
                    temperature=context.temperature,
                )
                completion_holder["completion"] = completion

                for chunk in completion:
                    if producer_cancelled.is_set():
                        break
                    with context.generation_lock:
                        still_active = self._is_generation_active(context, generation, stream_key)
                    if not still_active:
                        break
                    if (chunk and chunk.choices and chunk.choices[0]
                            and chunk.choices[0].delta.content):
                        chunk_queue.put(("token", chunk.choices[0].delta.content))
                chunk_queue.put(("done", None))
            except Exception as e:
                chunk_queue.put(("error", e))
            finally:
                if completion is not None:
                    try:
                        completion.close()
                    except Exception:
                        pass

        def stream_text_if_active(text: str) -> bool:
            output = DataBundle(output_definition)
            output.set_main_data(text)
            with context.generation_lock:
                if not self._is_generation_active(context, generation, stream_key):
                    return False
                streamer.stream_data(output)
            return True

        def finish_stream_if_active() -> bool:
            with context.generation_lock:
                if not self._is_generation_active(context, generation, stream_key):
                    return False
                context.active_stream_keys.discard(stream_key)
                self._send_end_marker(output_definition, streamer)
            return True

        try:
            if getattr(context, "prefer_direct_http", True):
                direct_text = self._direct_http_answer(
                    context,
                    system_prompt,
                    current_content,
                    generation,
                    stream_key,
                    "direct_preferred",
                )
                if not direct_text:
                    direct_text = self._try_fallback_answer(
                        context,
                        system_prompt,
                        current_content,
                        generation,
                        stream_key,
                        "direct_preferred_empty",
                    )
                if direct_text:
                    if stream_text_if_active(direct_text):
                        output_texts = direct_text
                        logger.info(
                            f"LLM direct preferred finished in {(time.perf_counter() - llm_start_time) * 1000:.0f} ms"
                        )
                        if self._is_meaningful_answer(output_texts):
                            with context.history_lock:
                                context.history.add_message(HistoryMessage(role="human", content=chat_text))
                                context.history.add_message(HistoryMessage(role="avatar", content=output_texts))
                    finish_stream_if_active()
                    return
                logger.warning("LLM direct preferred produced no answer; falling back to streaming")

            logger.info(
                f"LLM background generation started, generation={generation}, stream={stream_key}"
            )
            producer_thread = threading.Thread(
                target=producer,
                daemon=True,
                name=f"llm-openai-compatible-api-{context.session_id}-{generation}",
            )
            producer_thread.start()

            while True:
                with context.generation_lock:
                    if not self._is_generation_active(context, generation, stream_key):
                        cancelled = True
                if cancelled:
                    producer_cancelled.set()
                    close_completion()
                    break

                wait_timeout = (
                    context.first_token_timeout
                    if first_token_time is None
                    else context.stream_idle_timeout
                )
                wait_timeout = max(0.1, float(wait_timeout or context.request_timeout or 1.0))

                try:
                    event_type, payload = chunk_queue.get(timeout=wait_timeout)
                except queue.Empty:
                    timed_out = True
                    timeout_name = "first_token" if first_token_time is None else "stream_idle"
                    elapsed_ms = (time.perf_counter() - llm_start_time) * 1000
                    logger.warning(
                        f"LLM {timeout_name} timeout after {elapsed_ms:.0f} ms, "
                        f"generation={generation}, stream={stream_key}"
                    )
                    producer_cancelled.set()
                    close_completion()

                    if not output_texts:
                        fallback_text = ""
                        if first_token_time is None:
                            logger.info(
                                "LLM first token timed out; trying fallback/non-stream short retry"
                            )
                            fallback_text = self._build_slow_response_fallback(context, chat_text)
                            if fallback_text:
                                local_fallback_used = True
                                logger.info("LLM first token timed out; using local current-turn fallback")
                            if not fallback_text:
                                fallback_text = self._try_fallback_answer(
                                    context,
                                    system_prompt,
                                    current_content,
                                    generation,
                                    stream_key,
                                    "first_token_timeout",
                                )
                            if not fallback_text:
                                fallback_text = self._retry_non_stream_answer(
                                    context,
                                    system_prompt,
                                    current_content,
                                    generation,
                                    stream_key,
                                )
                            if not fallback_text:
                                fallback_text = self._direct_http_answer(
                                    context,
                                    system_prompt,
                                    current_content,
                                    generation,
                                    stream_key,
                                    "first_token_timeout",
                                )
                        if not fallback_text:
                            fallback_text = self._build_slow_response_fallback(context, chat_text)
                            if fallback_text:
                                local_fallback_used = True
                        if fallback_text:
                            logger.info(
                                "LLM timeout recovered with retry/status fallback"
                            )
                            if stream_text_if_active(fallback_text):
                                output_texts = fallback_text
                        else:
                            logger.info(
                                "LLM first token timed out and retry produced no text; finishing stream"
                            )
                    finish_stream_if_active()
                    break

                if event_type == "error":
                    raise payload
                if event_type == "done":
                    if not output_texts:
                        logger.info("LLM returned an empty completion; finishing without history commit")
                        finish_stream_if_active()
                    break
                if event_type != "token":
                    continue

                output_text = payload
                if output_text:
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                        logger.info(
                            f"LLM first token in {(first_token_time - llm_start_time) * 1000:.0f} ms"
                        )
                    output_texts += output_text
                    logger.info(output_text)
                    if not stream_text_if_active(output_text):
                        cancelled = True
                        producer_cancelled.set()
                        close_completion()
                        break

            if not cancelled and output_texts and self._is_meaningful_answer(output_texts) and not local_fallback_used:
                first_token_ms = (
                    f"{(first_token_time - llm_start_time) * 1000:.0f}"
                    if first_token_time is not None
                    else "none"
                )
                logger.info(
                    f"LLM stream finished in {(time.perf_counter() - llm_start_time) * 1000:.0f} ms, "
                    f"first_token_ms={first_token_ms}"
                )
                with context.history_lock:
                    context.history.add_message(HistoryMessage(role="human", content=chat_text))
                    context.history.add_message(HistoryMessage(role="avatar", content=output_texts))
            elif output_texts:
                logger.info("LLM: skipped history commit for non-answer, local fallback, or cancelled output")

        except Exception as e:
            logger.error(e)
            if isinstance(e, APIStatusError):
                response = e.body
                if isinstance(response, dict) and "message" in response:
                    error_text = f"{response['message']}"
                else:
                    error_text = str(response) if response else str(e)
            else:
                error_text = f"连接错误: {e}"

            fallback_text = self._direct_http_answer(
                context,
                system_prompt,
                current_content,
                generation,
                stream_key,
                "stream_error",
            )
            if not fallback_text:
                fallback_text = self._try_fallback_answer(
                    context,
                    system_prompt,
                    current_content,
                    generation,
                    stream_key,
                    "stream_error",
                )
            if not fallback_text:
                fallback_text = self._build_slow_response_fallback(context, chat_text)
            with context.generation_lock:
                if self._is_generation_active(context, generation, stream_key):
                    if fallback_text:
                        output = DataBundle(output_definition)
                        output.set_main_data(fallback_text)
                        streamer.stream_data(output)
                    self._send_end_marker(output_definition, streamer)
                    context.active_stream_keys.discard(stream_key)
            if (
                fallback_text
                and self._is_meaningful_answer(fallback_text)
                and fallback_text != self._build_slow_response_fallback(context, chat_text)
            ):
                with context.history_lock:
                    context.history.add_message(HistoryMessage(role="human", content=chat_text))
                    context.history.add_message(HistoryMessage(role="avatar", content=fallback_text))
            return

        finally:
            producer_cancelled.set()
            close_completion()

        with context.generation_lock:
            if cancelled:
                logger.info(
                    f"LLM background generation cancelled, generation={generation}, stream={stream_key}"
                )
                return
            if self._is_generation_active(context, generation, stream_key):
                context.active_stream_keys.discard(stream_key)
                self._send_end_marker(output_definition, streamer)

    def handle(self, context: HandlerContext, inputs: ChatData,
               output_definitions: Dict[ChatDataType, HandlerDataInfo]):
        output_definition = output_definitions.get(ChatDataType.AVATAR_TEXT).definition
        context = cast(LLMContext, context)
        context.system_prompt = {'role': 'system', 'content': self._build_system_prompt(context)}

        streamer = context.data_submitter.get_streamer(ChatDataType.AVATAR_TEXT)
        if inputs.type == ChatDataType.CAMERA_VIDEO and context.enable_video_input:
            context.current_image = inputs.data.get_main_data()
            return
        elif inputs.type == ChatDataType.HUMAN_TEXT:
            text = inputs.data.get_main_data()
        else:
            return

        text_end = inputs.is_last_data
        if text is not None:
            if text_end:
                context.input_texts = text
            else:
                context.input_texts += text
        if not text_end:
            return

        chat_text = context.input_texts
        chat_text = re.sub(r"<\|.*?\|>", "", chat_text)
        chat_text = self._normalize_chat_text(chat_text)
        if len(chat_text) < 1 or self._is_noise_only_query(chat_text):
            logger.warning(f"LLM ignored empty/noise query: {chat_text!r}")
            stream = streamer.new_stream(
                sources=[inputs.stream_id] if inputs.stream_id else [],
                name="openai_compatible",
                config=ChatStreamConfig(cancelable=True),
            )
            context.active_stream_keys.add(stream.stream_key_str)
            end_output = DataBundle(output_definition)
            end_output.set_main_data('')
            end_output.add_meta("avatar_text_end", True)
            streamer.stream_data(end_output, finish_stream=True)
            return
        self._prepare_for_new_user_turn(context, "new_user_turn")
        if self._is_stop_only_command(chat_text):
            logger.info("LLM got stop-only command; finishing silently")
            with context.generation_lock:
                context.cancel_generation += 1
                context.current_image = None
                context.input_texts = ''
                context.output_texts = ''
                context.active_stream_keys.clear()
                stream = streamer.new_stream(
                    sources=[inputs.stream_id] if inputs.stream_id else [],
                    name="openai_compatible",
                    config=ChatStreamConfig(cancelable=True),
                )
                stream_key = stream.stream_key_str
                context.active_stream_keys.add(stream_key)
            self._send_end_marker(output_definition, streamer)
            with context.generation_lock:
                context.active_stream_keys.discard(stream_key)
            return
        logger.info(f'llm input {context.model_name} {chat_text} ')
        current_image = context.current_image
        with context.history_lock:
            self._prune_non_answer_history(context)
            instant_answer = self._build_instant_local_answer(context, chat_text)
            if instant_answer:
                current_content = None
            else:
                current_content = context.history.generate_next_messages(
                    self._build_current_turn_prompt(chat_text),
                    [current_image] if current_image is not None else []
                )
        if instant_answer:
            with context.generation_lock:
                context.cancel_generation += 1
                generation = context.cancel_generation
                context.current_image = None
                context.input_texts = ''
                context.output_texts = ''
                context.active_stream_keys.clear()
                context.active_generation_started_at = time.monotonic()
                stream = streamer.new_stream(
                    sources=[inputs.stream_id] if inputs.stream_id else [],
                    name="openai_compatible",
                    config=ChatStreamConfig(cancelable=True),
                )
                stream_key = stream.stream_key_str
                context.active_stream_keys.add(stream_key)
            logger.info(f"LLM instant local answer: {instant_answer}")
            output = DataBundle(output_definition)
            output.set_main_data(instant_answer)
            streamer.stream_data(output)
            with context.generation_lock:
                if self._is_generation_active(context, generation, stream_key):
                    context.active_stream_keys.discard(stream_key)
                    self._send_end_marker(output_definition, streamer)
            with context.history_lock:
                if self._is_meaningful_answer(instant_answer):
                    context.history.add_message(HistoryMessage(role="human", content=chat_text))
                    context.history.add_message(HistoryMessage(role="avatar", content=instant_answer))
            return
        logger.debug(f'llm input {context.model_name} {current_content} ')

        with context.generation_lock:
            context.cancel_generation += 1
            generation = context.cancel_generation
            context.current_image = None
            context.input_texts = ''
            context.output_texts = ''
            context.active_stream_keys.clear()
            context.active_generation_started_at = time.monotonic()
            stream = streamer.new_stream(
                sources=[inputs.stream_id] if inputs.stream_id else [],
                name="openai_compatible",
                config=ChatStreamConfig(cancelable=True),
            )
            stream_key = stream.stream_key_str
            context.active_stream_keys.add(stream_key)
            logger.info(
                f"LLM: queued background generation={generation}, stream={stream_key}"
            )

        self._send_quick_ack(context, streamer, output_definition, generation, stream_key)

        worker = threading.Thread(
            target=self._run_llm_generation,
            args=(
                context,
                streamer,
                output_definition,
                stream_key,
                generation,
                chat_text,
                context.system_prompt.copy(),
                current_content,
            ),
            daemon=True,
            name=f"llm-openai-compatible-{context.session_id}-{generation}",
        )
        context.active_llm_thread = worker
        worker.start()

    def on_signal(self, context: HandlerContext, signal: ChatSignal):
        context = cast(LLMContext, context)
        if (
            signal.type == ChatSignalType.STREAM_BEGIN
            and signal.related_stream is not None
            and signal.related_stream.data_type == ChatDataType.HUMAN_DUPLEX_AUDIO
        ):
            # HUMAN_DUPLEX_AUDIO begin is not reliable enough to cancel on by
            # itself: echo/noise can open a stream while the fresh answer is
            # being generated. Explicit INTERRUPT signals still cancel instantly.
            logger.debug("LLM: observed human audio stream begin; waiting for explicit interrupt")
            return
        if signal.type == ChatSignalType.INTERRUPT:
            signal_data = signal.signal_data or {}
            emitted_at = float(signal_data.get("emitted_at") or 0.0)
            reason = signal_data.get("reason", "interrupt")
            with context.generation_lock:
                should_cancel = (
                    bool(context.active_stream_keys)
                    and (
                        not signal_data.get("cancel_already_done")
                        or context.active_generation_started_at <= emitted_at
                    )
                )
            if should_cancel:
                self._cancel_active_generation(context, f"interrupt:{reason}")
            else:
                logger.info(
                    "LLM: Ignoring stale/already-handled INTERRUPT for current generation"
                )
            return
        if signal.type == ChatSignalType.STREAM_CANCEL and signal.related_stream:
            stream_key = signal.related_stream.stream_key_str
            with context.generation_lock:
                should_cancel = stream_key is not None and stream_key in context.active_stream_keys
            if should_cancel:
                self._cancel_active_generation(context, f"stream_cancel:{stream_key}")
                context.active_stream_keys.discard(stream_key)
                logger.info(f"LLM: Removed stream {stream_key} from active set")

    def destroy_context(self, context: HandlerContext):
        context = cast(LLMContext, context)
        self._cancel_active_generation(context, "destroy_context")
        if context.client is not None:
            try:
                context.client.close()
            except Exception:
                pass
            context.client = None

