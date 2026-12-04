from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


def _log(progress: Any, message: str) -> None:
    if progress is not None and hasattr(progress, "log"):
        try:
            progress.log(message)
        except Exception:
            logger.info(message)
    else:
        logger.info(message)


def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio.astype(np.float32, copy=False)

    if audio.size == 0:
        return audio.astype(np.float32, copy=False)

    duration = len(audio) / float(orig_sr)
    target_len = int(duration * target_sr)

    x_old = np.linspace(0.0, duration, num=len(audio), endpoint=False)
    x_new = np.linspace(0.0, duration, num=target_len, endpoint=False)

    return np.interp(x_new, x_old, audio).astype(np.float32, copy=False)


def _make_vad_segment(start: float, end: float):
    try:
        from core.types import VadSegment

        try:
            return VadSegment(
                start=start,
                end=end,
                audio_path=Path(""),
                raw_audio=None,
            )
        except TypeError:
            return VadSegment(start=start, end=end)
    except Exception:
        return SimpleNamespace(
            start=start,
            end=end,
            audio_path=Path(""),
            raw_audio=None,
        )


class SileroVadService:
    """
    Silero VAD service.

    Preferred backend: pip package `silero-vad` (weights bundled, offline).
    Fallback: torch.hub with trust_repo=True (network on first run, then cached).
    """

    def __init__(self, config: Any = None):
        self._config = config
        self._model = None
        self._get_speech_timestamps = None

    def _cfg(self, key: str, default: Any) -> Any:
        vad = getattr(self._config, "vad", None)

        if vad is None and isinstance(self._config, dict):
            vad = self._config.get("vad")

        if vad is None:
            return default

        if isinstance(vad, dict):
            return vad.get(key, default)

        value = getattr(vad, key, default)

        return default if value is None else value

    def _load(self) -> None:
        if self._model is not None and self._get_speech_timestamps is not None:
            return

        # Preferred: pip package, weights bundled, works offline.
        try:
            from silero_vad import load_silero_vad, get_speech_timestamps

            self._model = load_silero_vad()
            self._get_speech_timestamps = get_speech_timestamps
            logger.info("Silero VAD loaded from silero-vad package")
            return
        except ImportError:
            logger.warning("silero-vad package not installed, trying torch.hub")
        except Exception as exc:
            logger.warning("silero-vad package failed: %s", exc)

        # Fallback: torch.hub. NOTE: trust_repo is a torch.hub.load parameter;
        # any unknown kwarg is forwarded to the model entrypoint and crashes it.
        try:
            import torch

            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                onnx=False,
                trust_repo=True,
                skip_validation=True,
            )

            self._model = model
            self._get_speech_timestamps = utils[0]
            logger.info("Silero VAD loaded via torch.hub")
        except Exception as exc:
            raise RuntimeError(
                "Silero VAD unavailable. Install: pip install silero-vad"
            ) from exc

    def segment(
        self,
        audio: np.ndarray,
        sample_rate: int,
        progress: Optional[Any] = None,
    ) -> List[Any]:
        self._load()

        if sample_rate != 16000:
            _log(progress, f"VAD resample: {sample_rate} -> 16000")
            audio = _resample(audio, sample_rate, 16000)
            sample_rate = 16000

        import torch

        threshold = float(self._cfg("threshold", 0.5) or 0.5)
        min_speech_duration_ms = int(self._cfg("min_speech_duration_ms", 250) or 250)
        min_silence_duration_ms = int(self._cfg("min_silence_duration_ms", 300) or 300)
        speech_pad_ms = int(self._cfg("speech_pad_ms", 100) or 100)
        window_size_samples = int(self._cfg("window_size_samples", 512) or 512)

        tensor = torch.from_numpy(np.ascontiguousarray(audio)).float()

        kwargs = {
            "sampling_rate": sample_rate,
            "threshold": threshold,
            "min_speech_duration_ms": min_speech_duration_ms,
            "min_silence_duration_ms": min_silence_duration_ms,
            "speech_pad_ms": speech_pad_ms,
            "return_seconds": False,
        }

        if window_size_samples > 0:
            kwargs["window_size_samples"] = window_size_samples

        try:
            speech_timestamps = self._get_speech_timestamps(tensor, self._model, **kwargs)
        except TypeError:
            kwargs.pop("window_size_samples", None)

            try:
                speech_timestamps = self._get_speech_timestamps(
                    tensor,
                    self._model,
                    **kwargs,
                )
            except TypeError:
                kwargs.pop("return_seconds", None)
                speech_timestamps = self._get_speech_timestamps(
                    tensor,
                    self._model,
                    **kwargs,
                )

        segments: List[Any] = []

        if not speech_timestamps:
            _log(progress, "VAD: speech not found")
            return segments

        # Some backends may return seconds even when return_seconds=False.
        max_end = max(float(item.get("end", 0.0)) for item in speech_timestamps)
        audio_duration = len(audio) / float(sample_rate)
        already_seconds = max_end < 1000.0 and audio_duration > 2.0
        divisor = 1.0 if already_seconds else float(sample_rate)

        for item in speech_timestamps:
            start = float(item.get("start", 0.0)) / divisor
            end = float(item.get("end", 0.0)) / divisor

            if end <= start:
                continue

            segments.append(_make_vad_segment(start, end))

        _log(progress, f"VAD: {len(segments)} speech segments")
        return segments

    def extract_segment_audio(
        self,
        audio: np.ndarray,
        sample_rate: int,
        segment: Any,
    ) -> np.ndarray:
        start = float(getattr(segment, "start", 0.0))
        end = float(getattr(segment, "end", 0.0))

        a = int(start * sample_rate)
        b = int(end * sample_rate)

        return audio[a:b]

    def unload(self) -> None:
        self._model = None
        self._get_speech_timestamps = None
        logger.info("Silero VAD unloaded")