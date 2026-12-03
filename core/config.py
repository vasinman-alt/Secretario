from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger(__name__)


DEFAULT_CONFIG: Dict[str, Any] = {
    "app": {
        "name": "Secretario",
        "version": "2.1.0",
        "language": "ru",
    },
    "paths": {
        "models_dir": "models",
        "output_dir": "output",
        "logs_dir": "logs",
        "enrollment_dir": "enrollment",
        "cache_dir": ".cache",
    },
    "audio": {
        "sample_rate": 16000,
        "mono": True,
        "supported_extensions": [
            ".wav",
            ".mp3",
            ".m4a",
            ".aac",
            ".amr",
            ".ogg",
            ".flac",
        ],
    },
    "asr": {
        "backend": "gigaam",
        "model": "gigaam",
        "model_path": None,
        "device": "cpu",
        "download_root": "models/asr",
        "language": "ru",
        "fp16_encoder": False,
        "use_flash": False,
    },
    "llm": {
        "model_path": "models/llm/model.gguf",
        "n_ctx": 8192,
        "n_threads": 4,
        "n_gpu_layers": 0,
        "temperature": 0.1,
        "top_p": 0.95,
        "repeat_penalty": 1.1,
        "max_tokens": 2048,
        "prompt_dir": "core/llm/prompts",
        "system_prompt_path": None,
        "user_prompt_path": None,
        "system_prompt": "",
        "user_template": "",
        "analysis_timeout_sec": 600,
    },
    "vad": {
        "backend": "silero",
        "threshold": 0.5,
        "min_silence_duration_ms": 300,
        "speech_pad_ms": 100,
        "min_speech_duration_ms": 250,
        "window_size_samples": 512,
    },
    "speaker_id": {
        "backend": "ecapa",
        "threshold": 0.5,
        "unknown_label": "Неопределённо",
        "enrollment_dir": "enrollment",
        "max_enrollment_seconds": 30,
    },
    "analysis": {
        "extract_contacts": True,
        "extract_dates": True,
        "extract_amounts": True,
        "extract_reminders": True,
        "terms_path": "terms.json",
    },
    "ui": {
        "width": 1280,
        "height": 720,
        "min_width": 1024,
        "min_height": 700,
        "theme": "system",
    },
}


_BAD_KEYS = {
    "quantization_recommendation",
    "use_flash_attention",
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(base)

    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)

    return result


class ConfigView:
    """
    Universal config object with attribute and dict-like access.

    Examples:
        config.llm.model_path
        config["llm"]["model_path"]
        config.get("llm").get("model_path")
    """

    __slots__ = ("_data",)

    def __init__(self, data: Dict[str, Any] | None = None):
        object.__setattr__(self, "_data", dict(data or {}))

    def __getattr__(self, item: str) -> Any:
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)

        data = object.__getattribute__(self, "_data")

        if item in data:
            return _wrap(data[item])

        return None

    def __setattr__(self, key: str, value: Any) -> None:
        if key == "_data":
            object.__setattr__(self, key, value)
        else:
            self._data[key] = value

    def __getitem__(self, key: str) -> Any:
        if key in self._data:
            return _wrap(self._data[key])
        raise KeyError(key)

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self._data!r})"

    def get(self, key: str, default: Any = None) -> Any:
        if key in self._data:
            return _wrap(self._data[key])
        return _wrap(default)

    def keys(self):
        return self._data.keys()

    def values(self):
        return [_wrap(value) for value in self._data.values()]

    def items(self):
        return [(key, _wrap(value)) for key, value in self._data.items()]

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self._data)


def _wrap(value: Any) -> Any:
    if isinstance(value, dict):
        return ConfigView(value)

    if isinstance(value, list):
        return [_wrap(item) for item in value]

    return value


class Config(ConfigView):
    """
    Drop-in resilient config class.

    - ignores unknown keys;
    - merges user config with defaults;
    - supports attribute and dict access;
    - does not crash on old config.json fields.
    """

    def __init__(self, data: Dict[str, Any] | None = None):
        merged = _deep_merge(DEFAULT_CONFIG, data or {})
        super().__init__(merged)

    @classmethod
    def from_dict(cls, data: Dict[str, Any] | None) -> "Config":
        if isinstance(data, ConfigView):
            data = data.to_dict()

        if not isinstance(data, dict):
            data = {}

        return cls(data)

    def save(self, path: str | Path = "config.json") -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def _prompt_path_exists(value: str) -> bool:
    if not value:
        return False

    path = Path(value).expanduser()

    candidates = [
        path,
        Path(value),
        Path("core") / value,
        Path(__file__).resolve().parent / value,
        Path("core") / "llm" / "prompts" / path.name,
        Path(__file__).resolve().parent / "llm" / "prompts" / path.name,
    ]

    return any(candidate.exists() for candidate in candidates)


def _remove_bad_keys(data: Any) -> None:
    if isinstance(data, dict):
        for key in list(data.keys()):
            if key in _BAD_KEYS:
                data.pop(key, None)
            else:
                _remove_bad_keys(data[key])

    elif isinstance(data, list):
        for item in data:
            _remove_bad_keys(item)


def _remove_missing_prompt_paths(data: Any) -> None:
    if isinstance(data, dict):
        for key, value in list(data.items()):
            if (
                isinstance(value, str)
                and value.lower().endswith((".txt", ".md"))
                and "prompt" in key.lower()
            ):
                if not _prompt_path_exists(value):
                    data.pop(key, None)
            else:
                _remove_missing_prompt_paths(value)

    elif isinstance(data, list):
        for item in data:
            _remove_missing_prompt_paths(item)


def _sanitize_raw_config(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        return {}

    _remove_bad_keys(raw)
    return raw


def load_config_safe(path: str | Path | None = "config.json") -> Config:
    """
    Load config safely.

    - missing file -> defaults
    - broken JSON -> defaults
    - old/unknown keys -> ignored
    - missing prompt files -> removed from config
    """
    if path is None:
        return Config.from_dict({})

    path = Path(path)
    raw: Dict[str, Any] = {}

    try:
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.exception("Не удалось прочитать %s, использую конфиг по умолчанию", path)
        raw = {}

    if not isinstance(raw, dict):
        raw = {}

    raw = _sanitize_raw_config(raw)

    try:
        config = Config.from_dict(raw)
    except Exception:
        logger.exception("Ошибка загрузки конфига, использую конфиг по умолчанию")
        config = Config.from_dict({})

    _remove_missing_prompt_paths(config._data)

    return config