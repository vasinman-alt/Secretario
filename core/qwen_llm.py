from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent


DEFAULT_SYSTEM_PROMPT = (
    "Ты — ассистент для анализа телефонных разговоров. "
    "Отвечай на русском, кратко и по делу. "
    "Стенограмма разговора передаётся в сообщении пользователя."
)

DEFAULT_USER_TEMPLATE = (
    "Стенограмма разговора:\n"
    "{transcript}\n\n"
    "Сделай структурированный анализ разговора."
)


class LLMError(RuntimeError):
    """Base error for LLM service."""


@dataclass(frozen=True)
class LLMResult:
    text: str
    json: Optional[Any] = None
    raw: Optional[Dict[str, Any]] = None
    model: str = ""
    finish_reason: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "json": self.json,
            "model": self.model,
            "finish_reason": self.finish_reason,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }

    def keys(self) -> List[str]:
        return list(self.to_dict().keys())

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default

    if isinstance(obj, dict):
        return obj.get(key, default)

    return getattr(obj, key, default)


def _strip_think_tags(text: str) -> str:
    if not text:
        return ""

    text = re.sub(
        r"<think>.*?(</think>|$)",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    text = re.sub(
        r"<\|im_start\|>.*?<\|im_end\|>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    return text.strip()


def extract_json(text: str) -> Optional[Any]:
    if not text:
        return None

    text = text.strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    fence = re.search(
        r"```(?:json)?\s*(.*?)```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if fence:
        candidate = fence.group(1).strip()

        try:
            return json.loads(candidate)
        except Exception:
            pass

    for open_char, close_char in [("{", "}"), ("[", "]")]:
        start = text.find(open_char)
        end = text.rfind(close_char)

        if start != -1 and end != -1 and end > start:
            candidate = text[start:end + 1]

            try:
                return json.loads(candidate)
            except Exception:
                continue

    return None


def _default_threads(requested: Any) -> int:
    try:
        requested_int = int(requested)
    except Exception:
        requested_int = 0

    if requested_int > 0:
        return requested_int

    try:
        import psutil

        physical = psutil.cpu_count(logical=False)

        if physical and physical > 0:
            return max(1, physical)
    except Exception:
        pass

    logical = os.cpu_count() or 4
    return max(1, logical // 2)


def _find_gguf_in_dir(directory: Path) -> Optional[Path]:
    if not directory.is_dir():
        return None

    files = sorted(directory.glob("*.gguf"))

    if files:
        return files[0]

    return None


def _append_user_instruction(content: str, instruction: str) -> str:
    content = content.strip()

    if content.endswith("/no_think"):
        base = content[: -len("/no_think")].strip()
        return f"{base}\n\n{instruction}\n\n/no_think"

    return f"{content}\n\n{instruction}"


class QwenLLMService:
    """
    llama.cpp-based LLM service for Qwen-family models.

    Fixes:
    - uses create_chat_completion(), not Llama.__call__;
    - passes real system/user chat messages;
    - supports JSON mode via response_format where available;
    - strips Qwen thinking tags;
    - appends /no_think by default;
    - does not require prompt text inside system prompt.
    """

    def __init__(self, config: Any = None):
        llm_cfg = _get(config, "llm", None)
        paths_cfg = _get(config, "paths", None)

        model_path = _get(llm_cfg, "model_path", None) or _get(llm_cfg, "path", None)

        if model_path:
            self.model_path: Optional[Path] = Path(str(model_path)).expanduser()
        else:
            self.model_path = None

        models_dir = Path(_get(paths_cfg, "models_dir", "models") or "models")
        self.models_dir = models_dir

        self.n_ctx = int(_get(llm_cfg, "n_ctx", 8192) or 8192)
        self.n_threads = _default_threads(_get(llm_cfg, "n_threads", 0))
        self.n_gpu_layers = int(_get(llm_cfg, "n_gpu_layers", 0) or 0)
        self.n_batch = int(_get(llm_cfg, "n_batch", 512) or 512)

        self.temperature = float(_get(llm_cfg, "temperature", 0.1) or 0.1)
        self.top_p = float(_get(llm_cfg, "top_p", 0.95) or 0.95)
        self.repeat_penalty = float(_get(llm_cfg, "repeat_penalty", 1.1) or 1.1)
        self.max_tokens = int(_get(llm_cfg, "max_tokens", 2048) or 2048)

        self.chat_format = _get(llm_cfg, "chat_format", None)
        self.disable_thinking = bool(_get(llm_cfg, "disable_thinking", True))

        prompt_dir = _get(llm_cfg, "prompt_dir", "core/llm/prompts")
        self.prompt_dir = Path(prompt_dir or "core/llm/prompts")

        self.system_prompt_path = _get(llm_cfg, "system_prompt_path", None)
        self.user_prompt_path = _get(llm_cfg, "user_prompt_path", None)

        self.system_prompt = str(_get(llm_cfg, "system_prompt", "") or "")
        self.user_template = str(_get(llm_cfg, "user_template", "") or "")

        self._model = None

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _resolve_model_path(self) -> Path:
        search_dirs = [
            Path("models/llm"),
            Path("models"),
            ROOT / "models" / "llm",
            ROOT / "models",
            self.models_dir / "llm",
            self.models_dir,
        ]

        if self.model_path is not None:
            path = self.model_path

            if path.exists():
                if path.is_dir():
                    found = _find_gguf_in_dir(path)

                    if found:
                        return found

                    raise LLMError(f"LLM model directory has no .gguf file: {path}")

                return path

            for directory in search_dirs:
                candidate = directory / path.name

                if candidate.exists():
                    return candidate

            root_candidate = ROOT / path

            if root_candidate.exists():
                return root_candidate

            raise LLMError(f"LLM model file not found: {path}")

        for directory in search_dirs:
            found = _find_gguf_in_dir(directory)

            if found:
                logger.info("Auto-selected LLM model: %s", found)
                return found

        raise LLMError(
            "llm.model_path is not set and no .gguf model was found in models/ folders"
        )

    def _ensure_model(self):
        if self._model is not None:
            return self._model

        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise LLMError(
                "llama_cpp is not installed. Install: pip install llama-cpp-python"
            ) from exc

        model_path = self._resolve_model_path()

        kwargs: Dict[str, Any] = {
            "model_path": str(model_path),
            "n_ctx": self.n_ctx,
            "n_threads": self.n_threads,
            "n_gpu_layers": self.n_gpu_layers,
            "n_batch": self.n_batch,
            "verbose": False,
        }

        if self.chat_format:
            kwargs["chat_format"] = self.chat_format

        try:
            self._model = Llama(**kwargs)
        except TypeError:
            kwargs.pop("chat_format", None)
            self._model = Llama(**kwargs)

        return self._model

    # ------------------------------------------------------------------
    # Prompts
    # ------------------------------------------------------------------

    def _load_prompt(self, path_value: Any) -> str:
        if not path_value:
            return ""

        path = Path(str(path_value)).expanduser()

        candidates = [
            path,
            ROOT / path,
            self.prompt_dir / path.name,
            ROOT / self.prompt_dir / path.name,
            Path("core") / "llm" / "prompts" / path.name,
        ]

        for candidate in candidates:
            try:
                if candidate.exists():
                    return candidate.read_text(encoding="utf-8").strip()
            except Exception:
                logger.exception("Failed to read prompt file: %s", candidate)

        return ""

    def get_system_prompt(self) -> str:
        if self.system_prompt:
            text = self.system_prompt
        elif self.system_prompt_path:
            text = self._load_prompt(self.system_prompt_path)
        else:
            text = self._load_prompt(self.prompt_dir / "system_prompt.txt")

        if not text:
            text = DEFAULT_SYSTEM_PROMPT

        # Transcript must be in the user message, not in the system prompt.
        text = text.replace(
            "{transcript}",
            "Стенограмма разговора находится в сообщении пользователя.",
        )

        return text.strip()

    def get_user_template(self) -> str:
        if self.user_template:
            text = self.user_template
        elif self.user_prompt_path:
            text = self._load_prompt(self.user_prompt_path)
        else:
            text = self._load_prompt(self.prompt_dir / "user_prompt.txt")

        if not text:
            text = DEFAULT_USER_TEMPLATE

        return text.strip()

    def render_user_prompt(
        self,
        transcript: str,
        template: Optional[str] = None,
        extra: str = "",
    ) -> str:
        transcript = str(transcript or "").strip()
        template = str(template or self.get_user_template()).strip()

        if "{transcript}" in template:
            prompt = template.replace("{transcript}", transcript)
        elif template:
            prompt = f"{template}\n\n{transcript}"
        else:
            prompt = transcript

        if extra:
            prompt = f"{prompt}\n\n{extra}"

        return prompt.strip()

    # ------------------------------------------------------------------
    # Chat generation
    # ------------------------------------------------------------------

    def _build_messages(
        self,
        system_prompt: Optional[str],
        user_prompt: Optional[str],
    ) -> List[Dict[str, str]]:
        if system_prompt is None:
            system_prompt = self.get_system_prompt()

        system_prompt = str(system_prompt or "").strip()
        user_prompt = str(user_prompt or "").strip()

        if not user_prompt:
            raise LLMError("user_prompt is empty")

        if self.disable_thinking and "/no_think" not in user_prompt:
            user_prompt = f"{user_prompt}\n\n/no_think"

        messages: List[Dict[str, str]] = []

        if system_prompt:
            messages.append(
                {
                    "role": "system",
                    "content": system_prompt,
                }
            )

        messages.append(
            {
                "role": "user",
                "content": user_prompt,
            }
        )

        return messages

    def generate(
        self,
        system_prompt: Optional[str] = None,
        user_prompt: Optional[str] = None,
        *,
        messages: Optional[List[Dict[str, str]]] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repeat_penalty: Optional[float] = None,
        stop: Optional[Union[str, List[str]]] = None,
        json_mode: bool = False,
        response_format: Optional[Dict[str, Any]] = None,
        ensure_json_instruction: bool = True,
    ) -> LLMResult:
        model = self._ensure_model()

        if messages is None:
            if user_prompt is None:
                if system_prompt is None:
                    raise LLMError("user_prompt is required")

                user_prompt = system_prompt
                system_prompt = None

            messages = self._build_messages(system_prompt, user_prompt)

        if json_mode and ensure_json_instruction and messages:
            last_message = messages[-1]

            if last_message.get("role") == "user":
                content = str(last_message.get("content", ""))

                if "json" not in content.lower():
                    last_message["content"] = _append_user_instruction(
                        content,
                        "Верни только один валидный JSON-объект без комментариев и пояснений.",
                    )

        resolved_max_tokens = int(max_tokens if max_tokens is not None else self.max_tokens)

        if resolved_max_tokens <= 0:
            resolved_max_tokens = self.max_tokens

        kwargs: Dict[str, Any] = {
            "messages": messages,
            "max_tokens": resolved_max_tokens,
            "temperature": float(temperature if temperature is not None else self.temperature),
            "top_p": float(top_p if top_p is not None else self.top_p),
            "repeat_penalty": float(repeat_penalty if repeat_penalty is not None else self.repeat_penalty),
            "stream": False,
        }

        if stop:
            kwargs["stop"] = stop

        if json_mode and response_format is None:
            response_format = {"type": "json_object"}

        if response_format is not None:
            kwargs["response_format"] = response_format

        try:
            raw = model.create_chat_completion(**kwargs)
        except TypeError:
            if "response_format" in kwargs:
                kwargs.pop("response_format", None)
                raw = model.create_chat_completion(**kwargs)
            else:
                raise

        text = ""
        finish_reason = ""
        json_data: Optional[Any] = None

        if isinstance(raw, dict):
            choices = raw.get("choices") or []

            if choices:
                choice = choices[0]
                finish_reason = str(choice.get("finish_reason", "") or "")

                message = choice.get("message") or {}
                content = message.get("content", "")

                if isinstance(content, dict):
                    json_data = content
                    text = json.dumps(content, ensure_ascii=False)
                else:
                    text = str(content or "")
            else:
                text = str(raw.get("content", "") or "")

        text = _strip_think_tags(text)

        if json_data is None and (json_mode or text.strip().startswith(("{", "["))):
            json_data = extract_json(text)

        usage = raw.get("usage", {}) if isinstance(raw, dict) else {}

        return LLMResult(
            text=text.strip(),
            json=json_data,
            raw=raw if isinstance(raw, dict) else {"raw": raw},
            model=str(self.model_path or ""),
            finish_reason=finish_reason,
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
            total_tokens=int(usage.get("total_tokens", 0) or 0),
        )

    def generate_text(
        self,
        system_prompt: Optional[str] = None,
        user_prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        result = self.generate(system_prompt, user_prompt, **kwargs)
        return result.text

    def generate_json(
        self,
        system_prompt: Optional[str] = None,
        user_prompt: Optional[str] = None,
        *,
        raise_on_error: bool = True,
        **kwargs: Any,
    ) -> Optional[Any]:
        kwargs["json_mode"] = True

        result = self.generate(system_prompt, user_prompt, **kwargs)

        if result.json is None and raise_on_error:
            raise LLMError(
                "LLM did not return valid JSON. "
                f"Raw text starts with: {result.text[:200]!r}"
            )

        return result.json

    def analyze_transcript(
        self,
        transcript: str,
        *,
        system_prompt: Optional[str] = None,
        user_template: Optional[str] = None,
        json_mode: bool = True,
        **kwargs: Any,
    ) -> Any:
        user_prompt = self.render_user_prompt(transcript, template=user_template)

        if json_mode:
            return self.generate_json(
                system_prompt,
                user_prompt,
                **kwargs,
            )

        result = self.generate(
            system_prompt,
            user_prompt,
            json_mode=False,
            **kwargs,
        )

        return result.text

    def __call__(
        self,
        system_prompt: Optional[str] = None,
        user_prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> Any:
        return_result = bool(kwargs.pop("return_result", False))

        result = self.generate(
            system_prompt,
            user_prompt,
            **kwargs,
        )

        if return_result:
            return result

        return result.text


QwenLLM = QwenLLMService
LLMService = QwenLLMService

__all__ = [
    "QwenLLM",
    "QwenLLMService",
    "LLMService",
    "LLMError",
    "LLMResult",
    "extract_json",
]