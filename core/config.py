from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent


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
            ".wav", ".mp3", ".m4a", ".aac", ".amr", ".ogg", ".flac",
        ],
    },
    "asr": {
        "backend": "gigaam",
        "model": "v3_e2e_rnnt",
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
        "n_threads": 0,
        "n_gpu_layers": 0,
        "n_batch": 512,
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
        "auto_unload_after": False,
        "disable_thinking": True,
    },
    "vad": {
        "backend": "silero",
        "sample_rate": 16000,
        "threshold": 0.5,
        "min_silence_duration_ms": 300,
        "speech_pad_ms": 100,
        "min_speech_duration_ms": 250,
        "window_size_samples": 512,
    },
    "speaker_id": {
        "backend": "ecapa",
        "model_source": "speechbrain/spkrec-ecapa-voxceleb",
        "model_dir": None,
        "threshold": 0.5,
        "match_threshold": 0.40,
        "uncertain_threshold": 0.30,
        "min_embedding_duration_s": 0.3,
        "short_segment_duration_s": 1.0,
        "short_segment_margin": 0.05,
        "smoothing_max_gap_s": 2.0,
        "operator_label": "Оператор",
        "guest_label": "Собеседник",
        "uncertain_label": "Неопределённо",
        "unknown_label": "Неопределённо",
        "active_profile": "owner",
        "enrollment_dir": "enrollment",
        "max_enrollment_seconds": 30,
    },
    "enrollment": {
        "enrollment_dir": "enrollment",
        "default_profile": "owner",
        "sample_rate": 16000,
        "min_duration_s": 10.0,
        "record_duration_s": 25.0,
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
    """Доступ к словарю через атрибуты и индексы.

    Вложенные словари НЕ копируются: изменения сохраняются в оригинале.
    """

    __slots__ = ("_data",)

    def __init__(self, data: Optional[Dict[str, Any]] = None):
        # Не копируем: вложенные ConfigView должны видеть тот же словарь,
        # чтобы работало `config.llm.model_path = ...`.
        if data is None:
            data = {}
        object.__setattr__(self, "_data", data)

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
            return

        attr = getattr(type(self), key, None)

        if isinstance(attr, property) and attr.fset is not None:
            attr.fset(self, value)
            return

        self._data[key] = value

    def __getitem__(self, key: str) -> Any:
        if key in self._data:
            return _wrap(self._data[key])
        raise KeyError(key)

    def __setitem__(self, key: str, value: Any) -> None:
        self._data[key] = value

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
    """Устойчивый конфиг с обратной совместимостью со старым кодом."""

    def __init__(self, data: Optional[Dict[str, Any]] = None):
        merged = _deep_merge(DEFAULT_CONFIG, data or {})
        super().__init__(merged)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "Config":
        if isinstance(data, ConfigView):
            data = data.to_dict()
        if not isinstance(data, dict):
            data = {}
        return cls(data)

    @classmethod
    def load(cls, path: Union[str, Path, None] = "config.json") -> "Config":
        """Загружает конфиг из файла (старый API: AppConfig.load())."""
        return load_config_safe(path)

    def save(self, path: Union[str, Path, None] = None) -> None:
        if path is None:
            path = "config.json"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # ------------------------------------------------------------------
    # Legacy-свойства (используются старыми модулями)
    # ------------------------------------------------------------------

    @property
    def output_dir(self) -> str:
        return str(self._data.get("paths", {}).get("output_dir", "output"))

    @output_dir.setter
    def output_dir(self, value: str) -> None:
        self._data.setdefault("paths", {})["output_dir"] = str(value)

    @property
    def models_dir(self) -> str:
        return str(self._data.get("paths", {}).get("models_dir", "models"))

    @property
    def logs_dir(self) -> str:
        return str(self._data.get("paths", {}).get("logs_dir", "logs"))

    @property
    def speaker_id_model_path(self) -> str:
        model_dir = self._data.get("speaker_id", {}).get("model_dir")
        if model_dir:
            return str(model_dir)
        return str(Path(self.models_dir) / "speaker_id")

    @property
    def system_prompt_file(self) -> Path:
        return ROOT / "core" / "llm" / "prompts" / "conversation_analysis.txt"

    @property
    def stitching_prompt_file(self) -> Path:
        return ROOT / "core" / "llm" / "prompts" / "stitching.txt"

    @property
    def user_prompt_file(self) -> Path:
        return ROOT / "core" / "llm" / "prompts" / "user_template.txt"


# Старое имя для совместимости: from core import AppConfig
AppConfig = Config


# ----------------------------------------------------------------------
# Санитизация и безопасная загрузка
# ----------------------------------------------------------------------

def _prompt_path_exists(value: str) -> bool:
    if not value:
        return False

    p = Path(value).expanduser()

    candidates = [
        p,
        ROOT / value,
        ROOT / "core" / "llm" / "prompts" / p.name,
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


def load_config_safe(path: Union[str, Path, None] = "config.json") -> Config:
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


def load_config(path: Union[str, Path, None] = "config.json") -> Config:
    return load_config_safe(path)