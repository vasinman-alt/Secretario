from __future__ import annotations

import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _log(progress: Any, message: str) -> None:
    if progress is not None and hasattr(progress, "log"):
        try:
            progress.log(message)
        except Exception:
            logger.info(message)
    else:
        logger.info(message)


def _stage(progress: Any, stage: str, value: float, message: str = "") -> None:
    if progress is not None and hasattr(progress, "stage"):
        try:
            progress.stage(stage, value, message)
        except Exception:
            pass


def _cancelled(progress: Any) -> bool:
    if progress is None:
        return False

    cancelled = getattr(progress, "cancelled", False)

    if callable(cancelled):
        cancelled = cancelled()

    if not cancelled and hasattr(progress, "is_cancelled"):
        cancelled = progress.is_cancelled()

    return bool(cancelled)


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


def _normalize(embedding: np.ndarray) -> np.ndarray:
    embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(embedding))

    if norm <= 0.0:
        return embedding

    return embedding / norm


def _make_speaker_result(label: str, confidence: float, is_uncertain: bool):
    try:
        from core.types import SpeakerIdResult

        try:
            return SpeakerIdResult(
                label=label,
                confidence=confidence,
                is_uncertain=is_uncertain,
            )
        except TypeError:
            return SpeakerIdResult(label=label, confidence=confidence)
    except Exception:
        return SimpleNamespace(
            label=label,
            confidence=confidence,
            is_uncertain=is_uncertain,
        )


class EcapaService:
    """
    ECAPA-TDNN speaker identification.

    Improvements:
    - embeddings computed from 0.3 s (not 1.5 s), so short replies are labeled;
    - real cosine similarity is always reported;
    - stricter band for short segments;
    - context smoothing between confident neighbours.
    """

    def __init__(self, config: Any = None):
        self._config = config
        self._model = None
        self._enrollment_embedding: Optional[np.ndarray] = None
        self._enrollment_name: Optional[str] = None

    # ------------------------------------------------------------------
    # Config helpers
    # ------------------------------------------------------------------

    def _speaker_cfg(self):
        cfg = getattr(self._config, "speaker_id", None)

        if cfg is None and isinstance(self._config, dict):
            cfg = self._config.get("speaker_id")

        return cfg

    def _sp(self, key: str, default: Any) -> Any:
        cfg = self._speaker_cfg()

        if cfg is None:
            return default

        if isinstance(cfg, dict):
            value = cfg.get(key, default)
        else:
            value = getattr(cfg, key, default)

        return default if value is None else value

    def _model_dir(self) -> Path:
        cfg = self._speaker_cfg()
        paths = getattr(self._config, "paths", None)

        model_dir = None

        if isinstance(cfg, dict):
            model_dir = cfg.get("model_dir")
        elif cfg is not None:
            model_dir = getattr(cfg, "model_dir", None)

        if not model_dir:
            model_dir = getattr(self._config, "speaker_id_model_path", None)

        if not model_dir:
            models_dir = getattr(paths, "models_dir", None)

            if models_dir is None and isinstance(self._config, dict):
                models_dir = (self._config.get("paths") or {}).get("models_dir")

            models_dir = models_dir or "models"
            model_dir = Path(models_dir) / "speaker_id"

        return Path(model_dir).expanduser()

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------

    @staticmethod
    def _cleanup_broken_symlinks(directory: Path) -> None:
        try:
            for path in directory.iterdir():
                try:
                    if path.is_symlink() and not path.exists():
                        path.unlink()
                except OSError:
                    pass
        except Exception:
            pass

    def _load_via_snapshot(
        self,
        cls: Any,
        source: str,
        savedir: Path,
        original_exc: Exception,
    ):
        if Path(source).exists():
            raise original_exc

        try:
            from huggingface_hub import snapshot_download

            logger.info("Symlink strategy failed, downloading files directly to %s", savedir)

            snapshot_download(repo_id=source, local_dir=str(savedir))

            return cls.from_hparams(
                source=str(savedir),
                savedir=str(savedir),
                run_opts={"device": "cpu"},
            )
        except Exception:
            raise original_exc

    def _load(self) -> None:
        if self._model is not None:
            return

        savedir = self._model_dir()
        savedir.mkdir(parents=True, exist_ok=True)

        self._cleanup_broken_symlinks(savedir)

        required_files = ["hyperparams.yaml", "embedding_model.ckpt"]

        if all((savedir / name).exists() for name in required_files):
            os.environ.setdefault("HF_HUB_OFFLINE", "1")

        source = self._sp("model_source", "speechbrain/spkrec-ecapa-voxceleb")

        logger.info("Loading ECAPA-TDNN from %s into %s", source, savedir)

        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:
            from speechbrain.pretrained import EncoderClassifier

        LocalStrategy = None

        try:
            from speechbrain.utils.fetching import LocalStrategy
        except ImportError:
            try:
                from speechbrain.utils.parameter_transfer import LocalStrategy
            except ImportError:
                LocalStrategy = None

        kwargs = {
            "source": source,
            "savedir": str(savedir),
            "run_opts": {"device": "cpu"},
        }

        if LocalStrategy is not None:
            kwargs["local_strategy"] = LocalStrategy.COPY

        try:
            self._model = EncoderClassifier.from_hparams(**kwargs)
        except TypeError:
            kwargs.pop("local_strategy", None)

            try:
                self._model = EncoderClassifier.from_hparams(**kwargs)
            except OSError as exc:
                self._model = self._load_via_snapshot(
                    EncoderClassifier, source, savedir, exc
                )
        except OSError as exc:
            self._model = self._load_via_snapshot(
                EncoderClassifier, source, savedir, exc
            )

        logger.info("ECAPA-TDNN loaded")

    # ------------------------------------------------------------------
    # Enrollment
    # ------------------------------------------------------------------

    def set_enrollment(self, embedding: np.ndarray, name: str) -> None:
        self._enrollment_embedding = _normalize(embedding)
        self._enrollment_name = str(name or "Owner")
        logger.info(
            "Enrollment set: %s (dim=%d)",
            self._enrollment_name,
            len(self._enrollment_embedding),
        )

    def has_enrollment(self) -> bool:
        return self._enrollment_embedding is not None

    # ------------------------------------------------------------------
    # Raw similarity scores (used by identify + calibration)
    # ------------------------------------------------------------------

    def similarity_scores(
        self,
        audio: np.ndarray,
        sample_rate: int,
        vad_segments: List[Any],
        progress: Optional[Any] = None,
    ) -> List[Optional[float]]:
        """
        Cosine similarity to enrollment for each segment.

        Returns None for segments shorter than min_embedding_duration_s.
        """
        if not self.has_enrollment():
            raise RuntimeError("No enrollment set")

        self._load()

        if sample_rate != 16000:
            audio = _resample(audio, sample_rate, 16000)
            sample_rate = 16000

        min_emb_dur = float(self._sp("min_embedding_duration_s", 0.3) or 0.3)

        import torch

        reference = self._enrollment_embedding
        scores: List[Optional[float]] = []
        total = len(vad_segments)

        for index, segment in enumerate(vad_segments):
            if _cancelled(progress):
                raise InterruptedError("Cancelled by user")

            start = float(getattr(segment, "start", 0.0))
            end = float(getattr(segment, "end", start))
            duration = end - start

            _stage(
                progress,
                "speaker_id",
                (index + 1) / max(total, 1),
                f"Speaker ID {index + 1}/{total}",
            )

            if duration < min_emb_dur:
                scores.append(None)
                continue

            a = int(start * sample_rate)
            b = int(end * sample_rate)
            chunk = audio[a:b]

            if chunk.size < int(0.2 * sample_rate):
                scores.append(None)
                continue

            tensor = torch.from_numpy(
                np.ascontiguousarray(chunk, dtype=np.float32)
            ).unsqueeze(0)

            with torch.no_grad():
                embedding = self._model.encode_batch(tensor)

            embedding = _normalize(embedding.squeeze().numpy())

            similarity = float(np.dot(embedding, reference))
            scores.append(max(-1.0, min(1.0, similarity)))

        return scores

    # ------------------------------------------------------------------
    # Identification
    # ------------------------------------------------------------------

    def identify(
        self,
        audio: np.ndarray,
        sample_rate: int,
        vad_segments: List[Any],
        progress: Optional[Any] = None,
    ) -> List[Any]:
        uncertain_label = str(self._sp("uncertain_label", "Неопределённо") or "Неопределённо")

        if not self.has_enrollment():
            logger.warning("No enrollment set, all segments marked uncertain")
            return [
                _make_speaker_result(uncertain_label, 0.0, True)
                for _ in vad_segments
            ]

        scores = self.similarity_scores(audio, sample_rate, vad_segments, progress)

        operator_label = str(self._sp("operator_label", "Оператор") or "Оператор")
        guest_label = str(self._sp("guest_label", "Собеседник") or "Собеседник")

        match_th = float(self._sp("match_threshold", 0.5) or 0.5)
        guest_th = float(self._sp("uncertain_threshold", 0.35) or 0.35)
        short_dur = float(self._sp("short_segment_duration_s", 1.0) or 1.0)
        margin = float(self._sp("short_segment_margin", 0.05) or 0.05)
        smooth_gap = float(self._sp("smoothing_max_gap_s", 2.0) or 2.0)

        starts = [float(getattr(s, "start", 0.0)) for s in vad_segments]
        ends = [float(getattr(s, "end", 0.0)) for s in vad_segments]

        labels: List[str] = []
        confidences: List[float] = []
        uncertain_flags: List[bool] = []

        # Pass 1: threshold classification.
        for index, similarity in enumerate(scores):
            duration = ends[index] - starts[index]

            if similarity is None:
                labels.append(uncertain_label)
                confidences.append(0.0)
                uncertain_flags.append(True)
                continue

            extra = margin if duration < short_dur else 0.0
            hi = match_th + extra
            lo = guest_th - extra

            if similarity >= hi:
                labels.append(operator_label)
                uncertain_flags.append(False)
            elif similarity <= lo:
                labels.append(guest_label)
                uncertain_flags.append(False)
            else:
                labels.append(uncertain_label)
                uncertain_flags.append(True)

            confidences.append(similarity)

        # Pass 2: context smoothing for uncertain segments.
        smoothed = 0

        for index in range(len(labels)):
            if not uncertain_flags[index]:
                continue

            prev_label = None
            prev_gap = None

            for j in range(index - 1, -1, -1):
                if not uncertain_flags[j]:
                    prev_label = labels[j]
                    prev_gap = starts[index] - ends[j]
                    break

            next_label = None
            next_gap = None

            for j in range(index + 1, len(labels)):
                if not uncertain_flags[j]:
                    next_label = labels[j]
                    next_gap = starts[j] - ends[index]
                    break

            inherit = None

            if (
                prev_label is not None
                and next_label is not None
                and prev_label == next_label
                and prev_gap is not None
                and next_gap is not None
                and prev_gap <= smooth_gap
                and next_gap <= smooth_gap
            ):
                inherit = prev_label
            elif (
                prev_label is not None
                and prev_gap is not None
                and prev_gap <= 0.4
                and scores[index] is None
            ):
                inherit = prev_label
            elif (
                next_label is not None
                and next_gap is not None
                and next_gap <= 0.4
                and scores[index] is None
            ):
                inherit = next_label

            if inherit is not None:
                labels[index] = inherit
                smoothed += 1

        results = [
            _make_speaker_result(labels[i], confidences[i], uncertain_flags[i])
            for i in range(len(labels))
        ]

        confident = sum(1 for flag in uncertain_flags if not flag)

        _log(
            progress,
            f"Speaker ID: {confident}/{len(results)} confident, "
            f"{smoothed} smoothed by context",
        )

        return results

    # ------------------------------------------------------------------
    # Enrollment embedding
    # ------------------------------------------------------------------

    def compute_embedding(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        self._load()

        if sample_rate != 16000:
            audio = _resample(audio, sample_rate, 16000)
            sample_rate = 16000

        if audio.size == 0:
            raise ValueError("Empty audio for embedding")

        max_samples = 30 * sample_rate

        if audio.size > max_samples:
            start = (audio.size - max_samples) // 2
            audio = audio[start:start + max_samples]

        import torch

        tensor = torch.from_numpy(
            np.ascontiguousarray(audio, dtype=np.float32)
        ).unsqueeze(0)

        with torch.no_grad():
            embedding = self._model.encode_batch(tensor)

        return _normalize(embedding.squeeze().numpy())

    def unload(self) -> None:
        self._model = None
        self._enrollment_embedding = None
        self._enrollment_name = None
        logger.info("ECAPA unloaded")