from __future__ import annotations

import json
import logging
import re
import shutil
import time
import wave
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class EnrollmentError(RuntimeError):
    pass


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default

    if isinstance(obj, dict):
        return obj.get(key, default)

    value = getattr(obj, key, default)

    return default if value is None else value


def _sanitize_profile_name(name: str) -> str:
    name = str(name or "").strip()
    name = re.sub(r"[^\w\- ]+", "_", name)
    name = re.sub(r"\s+", "_", name)
    return name or "owner"


def _normalize(embedding: np.ndarray) -> np.ndarray:
    embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(embedding))

    if norm <= 0.0:
        return embedding

    return embedding / norm


def _make_profile(**kwargs: Any) -> Any:
    try:
        from core.types import EnrollmentProfile

        return EnrollmentProfile(**kwargs)
    except Exception:
        return SimpleNamespace(**kwargs)


def _decode_audio(path: Path, sample_rate: int = 16000):
    try:
        from core.gigaam import load_audio
    except ImportError:
        from core.asr.gigaam import load_audio

    result = load_audio(path, sample_rate=sample_rate)

    if isinstance(result, tuple) and len(result) >= 2:
        return result[0], int(result[1])

    raise EnrollmentError("Unsupported audio loader result")


def _save_npy_exact(path: Path, array: np.ndarray) -> None:
    """
    Write .npy WITHOUT numpy appending an extra extension.

    np.save("owner.emb", arr) creates "owner.emb.npy" — passing a file
    object prevents that.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "wb") as fh:
        np.save(fh, array, allow_pickle=False)


class EnrollmentService:
    """
    Voice enrollment profiles: enrollment/<name>.emb + <name>.meta.json

    Legacy compatibility: files written as <name>.emb.npy are migrated
    to <name>.emb automatically.
    """

    def __init__(
        self,
        config: Any = None,
        ecapa_provider: Optional[Callable[[], Any]] = None,
        vad_provider: Optional[Callable[[], Any]] = None,
    ):
        self._config = config
        self._ecapa_provider = ecapa_provider
        self._vad_provider = vad_provider
        self._own_vad = None

        self._dir = self._resolve_dir()
        self._dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Config / paths
    # ------------------------------------------------------------------

    def _resolve_dir(self) -> Path:
        enrollment_cfg = _get(self._config, "enrollment", None)
        speaker_cfg = _get(self._config, "speaker_id", None)
        paths_cfg = _get(self._config, "paths", None)

        enrollment_dir = (
            _get(enrollment_cfg, "enrollment_dir", None)
            or _get(speaker_cfg, "enrollment_dir", None)
            or _get(paths_cfg, "enrollment_dir", None)
            or "enrollment"
        )

        return Path(str(enrollment_dir)).expanduser()

    def _default_name(self) -> str:
        enrollment_cfg = _get(self._config, "enrollment", None)
        speaker_cfg = _get(self._config, "speaker_id", None)

        name = (
            _get(enrollment_cfg, "default_profile", None)
            or _get(speaker_cfg, "active_profile", None)
            or "owner"
        )

        return _sanitize_profile_name(name)

    def _min_duration(self) -> float:
        enrollment_cfg = _get(self._config, "enrollment", None)
        return float(_get(enrollment_cfg, "min_duration_s", 10.0) or 10.0)

    def _sample_rate(self) -> int:
        enrollment_cfg = _get(self._config, "enrollment", None)
        return int(_get(enrollment_cfg, "sample_rate", 16000) or 16000)

    def _emb_path(self, name: str) -> Path:
        return self._dir / f"{name}.emb"

    def _legacy_emb_path(self, name: str) -> Path:
        return self._dir / f"{name}.emb.npy"

    def _meta_path(self, name: str) -> Path:
        return self._dir / f"{name}.meta.json"

    def _resolve_emb_path(self, name: str) -> Optional[Path]:
        """
        Find embedding file, migrating legacy <name>.emb.npy if needed.
        """
        canonical = self._emb_path(name)

        if canonical.exists():
            return canonical

        legacy = self._legacy_emb_path(name)

        if legacy.exists():
            try:
                legacy.rename(canonical)
                logger.info("Migrated legacy enrollment file: %s -> %s", legacy, canonical)
                return canonical
            except OSError:
                logger.warning("Could not migrate %s, using it in place", legacy)
                return legacy

        return None

    # ------------------------------------------------------------------
    # Shared services
    # ------------------------------------------------------------------

    def _ecapa(self, ecapa: Optional[Any] = None) -> Any:
        if ecapa is not None:
            return ecapa

        if self._ecapa_provider is not None:
            return self._ecapa_provider()

        raise EnrollmentError(
            "EcapaService is not available. Pass ecapa explicitly or use ModelManager."
        )

    def _vad(self) -> Any:
        if self._vad_provider is not None:
            return self._vad_provider()

        if self._own_vad is None:
            from core.vad.silero import SileroVadService

            self._own_vad = SileroVadService(self._config)

        return self._own_vad

    # ------------------------------------------------------------------
    # Profiles
    # ------------------------------------------------------------------

    def list_profiles(self) -> List[str]:
        names = set()

        for path in self._dir.glob("*.emb"):
            names.add(path.stem)

        for path in self._dir.glob("*.emb.npy"):
            names.add(path.name[:-len(".emb.npy")])

        return sorted(names)

    def has_profile(self, profile_name: Optional[str] = None) -> bool:
        name = _sanitize_profile_name(profile_name or self._default_name())
        return self._resolve_emb_path(name) is not None

    def apply_to(self, ecapa: Any, profile_name: Optional[str] = None) -> bool:
        profile = self.load_profile(profile_name, ecapa=ecapa)
        return profile is not None

    def load_profile(
        self,
        profile_name: Optional[str] = None,
        ecapa: Optional[Any] = None,
    ) -> Optional[Any]:
        name = _sanitize_profile_name(profile_name or self._default_name())

        emb_path = self._resolve_emb_path(name)

        if emb_path is None:
            logger.warning("Enrollment profile not found: %s", self._emb_path(name))
            return None

        meta_path = self._meta_path(name)

        embedding = _normalize(np.load(emb_path, allow_pickle=False))

        meta: dict = {}

        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                logger.exception("Failed to read meta: %s", meta_path)

        try:
            target = self._ecapa(ecapa)
            target.set_enrollment(embedding, meta.get("name", name))
        except EnrollmentError:
            logger.warning("Profile loaded from disk, but ECAPA not available yet")

        return _make_profile(
            name=meta.get("name", name),
            embedding_path=emb_path,
            meta_path=meta_path,
            created_at=meta.get("created_at", ""),
            sample_rate=int(meta.get("sample_rate", 16000)),
            duration_s=float(meta.get("duration_s", 0.0)),
            source=meta.get("source", ""),
        )

    def get_default_profile(self) -> Optional[Any]:
        return self.load_profile(self._default_name())

    def delete_profile(self, profile_name: str) -> None:
        name = _sanitize_profile_name(profile_name)

        for path in (
            self._emb_path(name),
            self._legacy_emb_path(name),
            self._meta_path(name),
        ):
            if path.exists():
                path.unlink()

    def _save_profile(
        self,
        name: str,
        embedding: np.ndarray,
        sample_rate: int,
        duration_s: float,
        source: str,
        num_segments: int,
    ) -> Any:
        embedding = _normalize(embedding)

        emb_path = self._emb_path(name)
        meta_path = self._meta_path(name)

        _save_npy_exact(emb_path, embedding)

        # Remove stale legacy file if present.
        legacy = self._legacy_emb_path(name)
        if legacy.exists():
            try:
                legacy.unlink()
            except OSError:
                pass

        meta = {
            "name": name,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "sample_rate": int(sample_rate),
            "duration_s": float(duration_s),
            "source": source,
            "num_speech_segments": int(num_segments),
            "embedding_dim": int(len(embedding)),
        }

        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        logger.info("Profile saved: %s", emb_path)

        return _make_profile(
            name=name,
            embedding_path=emb_path,
            meta_path=meta_path,
            created_at=meta["created_at"],
            sample_rate=int(sample_rate),
            duration_s=float(duration_s),
            source=source,
        )

    # ------------------------------------------------------------------
    # Method 1: microphone recording
    # ------------------------------------------------------------------

    def record_from_microphone(
        self,
        duration_s: float = 25.0,
        sample_rate: int = 16000,
    ) -> Path:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise EnrollmentError(
                "sounddevice is not installed. Install: pip install sounddevice"
            ) from exc

        try:
            sd.query_devices(kind="input")
        except Exception as exc:
            raise EnrollmentError(
                "Микрофон не найден. Подключите микрофон или используйте "
                "«Эталон из файла звонка»."
            ) from exc

        logger.info("Recording %.1f sec from microphone...", duration_s)

        audio = sd.rec(
            int(duration_s * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
        )
        sd.wait()

        audio = np.asarray(audio, dtype=np.float32).flatten()

        out_path = self._dir / f"recording_{int(time.time())}.wav"
        audio_i16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")

        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio_i16.tobytes())

        logger.info("Recording saved: %s", out_path)
        return out_path

    # ------------------------------------------------------------------
    # Method 2: import file
    # ------------------------------------------------------------------

    def import_from_file(self, audio_path: Path | str) -> Path:
        src = Path(audio_path)

        if not src.exists():
            raise FileNotFoundError(f"Source file not found: {src}")

        dst = self._dir / f"imported_{int(time.time())}_{src.name}"
        shutil.copy2(src, dst)

        logger.info("Imported audio: %s -> %s", src, dst)
        return dst

    # ------------------------------------------------------------------
    # Main: build profile from audio file
    # ------------------------------------------------------------------

    def build_profile(
        self,
        audio_path: Path | str,
        profile_name: Optional[str] = None,
        ecapa: Optional[Any] = None,
        progress: Optional[Any] = None,
        start_s: Optional[float] = None,
        end_s: Optional[float] = None,
    ) -> Any:
        audio_path = Path(audio_path)
        name = _sanitize_profile_name(profile_name or self._default_name())
        target_sr = self._sample_rate()

        ecapa_service = self._ecapa(ecapa)

        def _log(message: str) -> None:
            logger.info(message)

            if progress is not None and hasattr(progress, "log"):
                try:
                    progress.log(message)
                except Exception:
                    pass

        audio, sr = _decode_audio(audio_path, sample_rate=target_sr)
        full_duration = len(audio) / float(sr)

        sliced = start_s is not None or end_s is not None

        if sliced:
            a_sec = max(0.0, float(start_s or 0.0))
            b_sec = float(end_s) if end_s is not None else full_duration

            if b_sec <= a_sec:
                raise EnrollmentError(
                    f"Неверный интервал: start={a_sec:.1f}, end={b_sec:.1f}"
                )

            if a_sec >= full_duration:
                raise EnrollmentError(
                    f"Начало интервала ({a_sec:.1f} с) за пределами файла "
                    f"({full_duration:.1f} с)"
                )

            b_sec = min(b_sec, full_duration)
            audio = audio[int(a_sec * sr):int(b_sec * sr)]

            _log(f"Эталон: фрагмент {a_sec:.1f}-{b_sec:.1f} с")

        duration = len(audio) / float(sr)
        min_duration = 5.0 if sliced else self._min_duration()

        if duration < min_duration:
            raise EnrollmentError(
                f"Аудио слишком короткое: {duration:.1f} сек "
                f"(минимум {min_duration:.0f} сек)"
            )

        _log(f"Эталон '{name}': {duration:.1f} сек, {sr} Гц")

        vad_segments = self._vad().segment(audio, sr, progress)

        if not vad_segments:
            raise EnrollmentError(
                "В записи эталона не обнаружена речь. "
                "Проверьте файл и попробуйте другой."
            )

        embeddings: List[np.ndarray] = []
        total_speech = 0.0
        max_total_speech = 90.0

        for seg in vad_segments:
            start = float(getattr(seg, "start", 0.0))
            end = float(getattr(seg, "end", start))

            chunk = audio[int(start * sr):int(end * sr)]

            if chunk.size < int(0.5 * sr):
                continue

            embeddings.append(ecapa_service.compute_embedding(chunk, sr))
            total_speech += end - start

            if total_speech >= max_total_speech:
                break

        if not embeddings:
            raise EnrollmentError(
                "Речевые сегменты слишком короткие для эталона (нужны реплики > 0.5 с)"
            )

        mean_emb = _normalize(np.mean(embeddings, axis=0))

        source = str(audio_path)

        if sliced:
            source = f"{audio_path} [{start_s or 0:.1f}-{end_s or full_duration:.1f}s]"

        profile = self._save_profile(
            name=name,
            embedding=mean_emb,
            sample_rate=sr,
            duration_s=total_speech,
            source=source,
            num_segments=len(embeddings),
        )

        ecapa_service.set_enrollment(mean_emb, name)

        _log(f"Эталон готов: {name} ({len(embeddings)} сегментов)")

        return profile

    # ------------------------------------------------------------------
    # Method 3: bootstrap from a processed call
    # ------------------------------------------------------------------

    def bootstrap_from_segments(
        self,
        audio: np.ndarray,
        sample_rate: int,
        vad_segments: List[Any],
        speaker_results: List[Any],
        profile_name: Optional[str] = None,
        ecapa: Optional[Any] = None,
    ) -> Optional[Any]:
        confident_ops = [
            (seg, res)
            for seg, res in zip(vad_segments, speaker_results)
            if getattr(res, "label", "") == "Оператор"
            and float(getattr(res, "confidence", 0.0)) > 0.7
        ]

        if len(confident_ops) < 3:
            logger.warning(
                "Not enough confident 'Operator' segments for bootstrap: %d",
                len(confident_ops),
            )
            return None

        ecapa_service = self._ecapa(ecapa)
        name = _sanitize_profile_name(profile_name or self._default_name())

        embeddings = []
        total = 0.0

        for seg, _ in confident_ops:
            start = float(getattr(seg, "start", 0.0))
            end = float(getattr(seg, "end", start))

            chunk = audio[int(start * sample_rate):int(end * sample_rate)]

            if chunk.size < int(0.5 * sample_rate):
                continue

            embeddings.append(ecapa_service.compute_embedding(chunk, sample_rate))
            total += end - start

        if not embeddings:
            return None

        mean_emb = _normalize(np.mean(embeddings, axis=0))

        profile = self._save_profile(
            name=name,
            embedding=mean_emb,
            sample_rate=sample_rate,
            duration_s=total,
            source="bootstrap_from_call",
            num_segments=len(embeddings),
        )

        ecapa_service.set_enrollment(mean_emb, name)

        logger.info("Bootstrap profile built from %d segments", len(embeddings))
        return profile

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def unload(self) -> None:
        if self._own_vad is not None:
            try:
                self._own_vad.unload()
            except Exception:
                pass

            self._own_vad = None