"""Canonical import path for GigaAM ASR. Implementation lives in core/gigaam.py."""
from core.gigaam import (
    GigaAM,
    GigaAMASR,
    GigaAMASRService,
    GigaAMError,
    GigaAMResult,
    GigaAMService,
    GigaAMWord,
    load_audio,
    transcribe,
    transcribe_audio,
)

__all__ = [
    "GigaAM",
    "GigaAMASR",
    "GigaAMASRService",
    "GigaAMError",
    "GigaAMResult",
    "GigaAMService",
    "GigaAMWord",
    "load_audio",
    "transcribe",
    "transcribe_audio",
]