from __future__ import annotations

import logging
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)


class GigaAMError(RuntimeError):
    """Base error for GigaAM ASR service."""


@dataclass(frozen=True)
class GigaAMWord:
    text: str
    start: float
    end: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "start": self.start,
            "end": self.end,
        }


@dataclass(frozen=True)
class GigaAMResult:
    text: str
    words: Tuple[GigaAMWord, ...] = ()
    language: str = "ru"
    duration_sec: float = 0.0
    sample_rate: int = 16000
    channels: int = 1
    model: str = "gigaam"
    backend: str = "gigaam"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "words": [word.to_dict() for word in self.words],
            "language": self.language,
            "duration_sec": self.duration_sec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "model": self.model,
            "backend": self.backend,
        }

    def keys(self) -> List[str]:
        return [
            "text",
            "words",
            "language",
            "duration_sec",
            "sample_rate",
            "channels",
            "model",
            "backend",
        ]

    def get(self, key: str, default: Any = None) -> Any:
        if key == "words":
            return [word.to_dict() for word in self.words]

        if hasattr(self, key):
            return getattr(self, key)

        return default

    def __getitem__(self, key: str) -> Any:
        if key == "words":
            return [word.to_dict() for word in self.words]

        if hasattr(self, key):
            return getattr(self, key)

        raise KeyError(key)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default

    if isinstance(obj, dict):
        return obj.get(key, default)

    return getattr(obj, key, default)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _prepare_audio(audio: Any, sample_rate: int = 16000) -> np.ndarray:
    """
    Convert input audio to mono float32 numpy array.

    Accepted shapes:
        (samples,)
        (channels, samples)
        (samples, channels)
    """
    if hasattr(audio, "cpu") and hasattr(audio, "numpy"):
        audio = audio.detach().cpu().numpy()

    audio = np.asarray(audio)

    if audio.size == 0:
        return np.empty(0, dtype=np.float32)

    if audio.dtype.kind == "i":
        info = np.iinfo(audio.dtype)
        audio = audio.astype(np.float32) / float(max(abs(info.min), info.max))
    elif audio.dtype.kind == "u":
        info = np.iinfo(audio.dtype)
        audio = audio.astype(np.float32)
        audio = (audio - float(info.max) / 2.0) / (float(info.max) / 2.0)
    else:
        audio = audio.astype(np.float32, copy=False)

    if audio.ndim == 0:
        audio = audio.reshape(1)

    if audio.ndim == 2:
        if audio.shape[0] <= 8:
            audio = audio.mean(axis=0)
        elif audio.shape[1] <= 8:
            audio = audio.mean(axis=1)
        else:
            audio = audio.mean(axis=0)

    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    audio = np.ascontiguousarray(audio, dtype=np.float32)

    return audio


def load_audio(
    path: Union[str, Path],
    sample_rate: int = 16000,
) -> Tuple[np.ndarray, int, int, float]:
    """
    Load audio file via PyAV.

    Returns:
        audio_f32, target_sample_rate, original_channels, duration_sec
    """
    try:
        import av
    except ImportError as exc:
        raise GigaAMError("PyAV is required for audio decoding. Install: pip install av") from exc

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        container = av.open(str(path))
    except Exception as exc:
        raise GigaAMError(f"Cannot open audio file: {path}") from exc

    try:
        audio_streams = container.streams.audio

        if not audio_streams:
            raise GigaAMError(f"No audio stream in file: {path}")

        stream = audio_streams[0]
        original_channels = int(stream.channels or 1)

        resampler = av.AudioResampler(
            format="s16",
            layout="mono",
            rate=sample_rate,
        )

        chunks: List[np.ndarray] = []

        def append_frame(frame) -> None:
            arr = frame.to_ndarray()

            if arr.size == 0:
                return

            if arr.ndim == 2:
                if arr.shape[0] <= 8:
                    arr = arr.mean(axis=0)
                elif arr.shape[1] <= 8:
                    arr = arr.mean(axis=1)
                else:
                    arr = arr.mean(axis=0)
            else:
                arr = arr.reshape(-1)

            chunks.append(arr.reshape(-1))

        for frame in container.decode(stream):
            try:
                for resampled in resampler.resample(frame):
                    append_frame(resampled)
            except Exception:
                logger.exception("Failed to resample audio frame")

        try:
            for resampled in resampler.resample(None):
                append_frame(resampled)
        except Exception:
            pass

        if not chunks:
            audio_i16 = np.empty(0, dtype=np.int16)
        else:
            audio_i16 = np.concatenate(chunks).astype(np.int16, copy=False)

        audio_f32 = audio_i16.astype(np.float32) / 32768.0
        duration_sec = float(len(audio_f32)) / float(sample_rate) if sample_rate else 0.0

        return audio_f32, sample_rate, original_channels, duration_sec

    except Exception as exc:
        raise GigaAMError(f"Failed to decode audio file: {path}") from exc
    finally:
        container.close()


class GigaAMService:
    """
    GigaAM ASR service.

    Uses correct local tensor inference:
    - no external ffmpeg for decoding;
    - audio is decoded/resampled by PyAV;
    - model receives torch tensor directly;
    - old broken parameters like use_flash_attention are ignored.
    """

    def __init__(self, config: Any = None):
        asr_cfg = _get(config, "asr", None)
        audio_cfg = _get(config, "audio", None)
        paths_cfg = _get(config, "paths", None)

        self.model_name = str(_get(asr_cfg, "model", "gigaam") or "gigaam")
        self.device = str(_get(asr_cfg, "device", "cpu") or "cpu")

        models_dir = Path(_get(paths_cfg, "models_dir", "models") or "models")
        download_root = _get(asr_cfg, "download_root", None)

        if download_root:
            self.download_root = Path(download_root)
        else:
            self.download_root = models_dir / "asr"

        self.fp16_encoder = bool(_get(asr_cfg, "fp16_encoder", False))
        self.use_flash = bool(_get(asr_cfg, "use_flash", False))
        self.sample_rate = int(_get(audio_cfg, "sample_rate", 16000) or 16000)
        self.language = str(_get(asr_cfg, "language", "ru") or "ru")

        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model

        try:
            import gigaam
        except ImportError as exc:
            raise GigaAMError("gigaam package is not installed") from exc

        self.download_root.mkdir(parents=True, exist_ok=True)

        kwargs = {
            "fp16_encoder": self.fp16_encoder,
            "use_flash": self.use_flash,
            "device": self.device,
            "download_root": str(self.download_root),
        }

        try:
            model = gigaam.load_model(self.model_name, **kwargs)
        except TypeError:
            kwargs.pop("use_flash", None)
            kwargs.pop("fp16_encoder", None)
            model = gigaam.load_model(self.model_name, **kwargs)

        self._model = model
        return model

    def transcribe(
        self,
        source: Union[str, Path, np.ndarray],
        language: Optional[str] = None,
    ) -> GigaAMResult:
        if isinstance(source, (str, Path)):
            audio, sample_rate, channels, duration_sec = load_audio(
                source,
                sample_rate=self.sample_rate,
            )
        else:
            audio = _prepare_audio(source, sample_rate=self.sample_rate)
            sample_rate = self.sample_rate
            channels = 1
            duration_sec = float(len(audio)) / float(sample_rate) if sample_rate else 0.0

        if audio.size == 0:
            return GigaAMResult(
                text="",
                words=(),
                language=language or self.language,
                duration_sec=duration_sec,
                sample_rate=sample_rate,
                channels=channels,
                model=self.model_name,
            )

        return self._transcribe_array(
            audio,
            language=language or self.language,
            duration_sec=duration_sec,
            sample_rate=sample_rate,
            channels=channels,
        )

    def transcribe_path(
        self,
        path: Union[str, Path],
        language: Optional[str] = None,
    ) -> GigaAMResult:
        return self.transcribe(path, language=language)

    def transcribe_array(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        sample_rate: Optional[int] = None,
        duration_sec: Optional[float] = None,
    ) -> GigaAMResult:
        audio = _prepare_audio(audio, sample_rate=sample_rate or self.sample_rate)

        if duration_sec is None:
            duration_sec = float(len(audio)) / float(sample_rate or self.sample_rate)

        return self._transcribe_array(
            audio,
            language=language or self.language,
            duration_sec=duration_sec,
            sample_rate=sample_rate or self.sample_rate,
            channels=1,
        )

    def _transcribe_array(
        self,
        audio: np.ndarray,
        language: str,
        duration_sec: float,
        sample_rate: int,
        channels: int,
    ) -> GigaAMResult:
        try:
            import torch
        except ImportError as exc:
            raise GigaAMError("torch is required for GigaAM inference") from exc

        model = self._ensure_model()

        audio = _prepare_audio(audio, sample_rate=sample_rate)

        if audio.size == 0:
            return GigaAMResult(
                text="",
                words=(),
                language=language,
                duration_sec=duration_sec,
                sample_rate=sample_rate,
                channels=channels,
                model=self.model_name,
            )

        try:
            if not hasattr(model, "forward") or not hasattr(model, "_decode"):
                raise GigaAMError("GigaAM model does not expose forward/_decode")

            wav = torch.from_numpy(audio).float().unsqueeze(0)
            wav = wav.to(self.device)

            lengths = torch.tensor([wav.shape[-1]], dtype=torch.long, device=wav.device)

            with torch.inference_mode():
                encoder_out, encoder_len = model.forward(wav, lengths)

                try:
                    decoded = model._decode(encoder_out, encoder_len, lengths, True)
                except TypeError:
                    decoded = model._decode(encoder_out, encoder_len, lengths)

            text, words_raw = self._parse_decoded(decoded)

        except Exception as exc:
            logger.warning("GigaAM forward/_decode failed, trying public transcribe API: %s", exc)

            try:
                text, words_raw = self._transcribe_with_public_api(model, audio)
            except Exception as exc2:
                raise GigaAMError("GigaAM inference failed") from exc2

        words = tuple(self._parse_words(words_raw))

        return GigaAMResult(
            text=text.strip(),
            words=words,
            language=language,
            duration_sec=duration_sec,
            sample_rate=sample_rate,
            channels=channels,
            model=self.model_name,
        )

    def _transcribe_with_public_api(
        self,
        model: Any,
        audio: np.ndarray,
    ) -> Tuple[str, Iterable[Any]]:
        """
        Fallback for models that do not expose forward/_decode.

        Writes temporary WAV locally, without external ffmpeg.
        """
        if not hasattr(model, "transcribe"):
            raise GigaAMError("GigaAM model has neither forward/_decode nor transcribe")

        audio = np.clip(audio, -1.0, 1.0)
        audio_i16 = (audio * 32767.0).astype("<i2")

        tmp_path: Optional[Path] = None

        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = Path(tmp.name)

            with wave.open(str(tmp_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self.sample_rate)
                wf.writeframes(audio_i16.tobytes())

            output = model.transcribe(str(tmp_path))
            return self._parse_public_output(output)

        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass

    def _parse_public_output(self, output: Any) -> Tuple[str, Iterable[Any]]:
        if output is None:
            return "", []

        if isinstance(output, str):
            return output.strip(), []

        if isinstance(output, dict):
            return str(output.get("text", "")), output.get("words", [])

        if isinstance(output, (list, tuple)) and output:
            first = output[0]

            if isinstance(first, dict):
                return str(first.get("text", "")), first.get("words", [])

            if isinstance(first, (list, tuple)) and first:
                text = str(first[0])
                words = first[1] if len(first) > 1 else []
                return text, words

        return str(output), []

    def _parse_decoded(self, decoded: Any) -> Tuple[str, Iterable[Any]]:
        if decoded is None:
            return "", []

        if isinstance(decoded, str):
            return decoded, []

        if isinstance(decoded, dict):
            return str(decoded.get("text", "")), decoded.get("words", [])

        if isinstance(decoded, (list, tuple)):
            if len(decoded) == 2 and isinstance(decoded[0], str):
                return decoded[0], decoded[1]

            if len(decoded) == 0:
                return "", []

            first = decoded[0]

            if isinstance(first, dict):
                return str(first.get("text", "")), first.get("words", [])

            if isinstance(first, (list, tuple)):
                if len(first) == 0:
                    return "", []

                if len(first) == 1:
                    return str(first[0]), []

                return str(first[0]), first[1]

            return str(first), []

        return str(decoded), []

    def _parse_words(self, words_raw: Any) -> List[GigaAMWord]:
        result: List[GigaAMWord] = []

        if not words_raw:
            return result

        for word in words_raw:
            try:
                if isinstance(word, dict):
                    text = str(word.get("text", word.get("word", ""))).strip()
                    start = _as_float(word.get("start", 0.0))
                    end = _as_float(word.get("end", start))
                else:
                    text = getattr(word, "text", None)

                    if text is None:
                        text = getattr(word, "word", None)

                    if text is None and isinstance(word, (list, tuple)) and len(word) > 0:
                        text = word[0]

                    text = str(text or "").strip()

                    start = getattr(word, "start", None)

                    if start is None and isinstance(word, (list, tuple)) and len(word) > 1:
                        start = word[1]

                    end = getattr(word, "end", None)

                    if end is None and isinstance(word, (list, tuple)) and len(word) > 2:
                        end = word[2]

                    start = _as_float(start, 0.0)
                    end = _as_float(end, start)

                if end < start:
                    end = start

                result.append(
                    GigaAMWord(
                        text=text,
                        start=start,
                        end=end,
                    )
                )
            except Exception:
                logger.exception("Failed to parse GigaAM word: %r", word)

        return result


def transcribe_audio(
    source: Union[str, Path, np.ndarray],
    config: Any = None,
    language: Optional[str] = None,
) -> GigaAMResult:
    service = GigaAMService(config)
    return service.transcribe(source, language=language)


def transcribe(
    source: Union[str, Path, np.ndarray],
    config: Any = None,
    language: Optional[str] = None,
) -> GigaAMResult:
    return transcribe_audio(source, config=config, language=language)


GigaAM = GigaAMService
GigaAMASR = GigaAMService
GigaAMASRService = GigaAMService

__all__ = [
    "GigaAM",
    "GigaAMASR",
    "GigaAMASRService",
    "GigaAMService",
    "GigaAMError",
    "GigaAMResult",
    "GigaAMWord",
    "load_audio",
    "transcribe",
    "transcribe_audio",
]