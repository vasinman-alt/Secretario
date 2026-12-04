"""Главный оркестратор конвейера Secretario 2.1."""
from __future__ import annotations

import contextlib
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional

logger = logging.getLogger(__name__)

try:
    from core.asr.gigaam import load_audio as decode_audio
except ImportError:
    from core.gigaam import load_audio as decode_audio


WEEKDAYS_RU = [
    "понедельник", "вторник", "среда", "четверг",
    "пятница", "суббота", "воскресенье",
]

FORBIDDEN_FILENAME_CHARS = '<>:"/\\|?*'
MIN_AUDIO_DURATION_S = 0.5
DATETIME_IN_FILENAME_RE = re.compile(r"\d{14}")


class PipelineError(RuntimeError):
    """Понятная ошибка конвейера — её текст можно показать пользователю."""


# ----------------------------------------------------------------------
# Хелперы
# ----------------------------------------------------------------------

def _safe_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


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


def _check_cancel(progress: Any) -> None:
    """Проверяет флаг отмены. Выбрасывает InterruptedError, если отмена запрошена."""
    if progress is None:
        return

    cancelled = getattr(progress, "cancelled", False)

    if callable(cancelled):
        cancelled = cancelled()

    if not cancelled and hasattr(progress, "is_cancelled"):
        ic = progress.is_cancelled
        cancelled = ic() if callable(ic) else ic

    if cancelled:
        raise InterruptedError("Отменено пользователем")


def _sanitize_filename(name: str) -> str:
    name = str(name or "")
    for ch in FORBIDDEN_FILENAME_CHARS:
        name = name.replace(ch, "_")
    name = "".join(c for c in name if ord(c) >= 32)
    name = name.rstrip(". ")
    return name or "output"


def _format_timestamp(seconds: float) -> str:
    mm = int(seconds // 60)
    ss = int(seconds % 60)
    return f"{mm:02d}:{ss:02d}"


def _extract_datetime_from_filename(path: Path) -> Optional[datetime]:
    for match in DATETIME_IN_FILENAME_RE.findall(path.stem):
        try:
            return datetime.strptime(match, "%Y%m%d%H%M%S")
        except ValueError:
            continue
    return None


def _ensure_call_datetime(metadata: Any, audio_path: Path) -> Any:
    existing = _safe_get(metadata, "call_datetime", None)
    if existing is not None:
        return metadata

    extracted = _extract_datetime_from_filename(audio_path)
    if extracted is None:
        return metadata

    fields = {}
    if metadata is not None:
        for key in ("client_name", "client_phone_raw", "full_name", "phone", "source"):
            value = _safe_get(metadata, key, None)
            if value is not None:
                fields[key] = value

    fields["call_datetime"] = extracted
    fields["source"] = _safe_get(metadata, "source", "filename_datetime")

    return SimpleNamespace(**fields)


# ----------------------------------------------------------------------
# Сервис
# ----------------------------------------------------------------------

class ConversationService:
    """Склеивает все модули конвейера в единый process()."""

    def __init__(self, manager: Any, config: Any):
        self._manager = manager
        self._config = config

    # ------------------------------------------------------------------
    # Главный метод
    # ------------------------------------------------------------------

    def process(
        self,
        audio_path: Path | str,
        progress: Optional[Any] = None,
        run_analysis: bool = True,
    ) -> Any:
        audio_path = Path(audio_path)
        logger.info("ConversationService.process(%s)", audio_path)

        # Первая проверка отмены — до любой работы
        _check_cancel(progress)

        if not audio_path.exists():
            raise PipelineError(f"Файл не найден: {audio_path}")

        _stage(progress, "download", 0.0, "Проверка моделей...")

        metadata = self._parse_metadata(audio_path)
        metadata = _ensure_call_datetime(metadata, audio_path)

        _check_cancel(progress)

        try:
            audio, sample_rate = self._load_audio(audio_path)
        except PipelineError:
            raise
        except Exception as exc:
            raise PipelineError(f"Не удалось прочитать аудиофайл: {exc}") from exc

        _check_cancel(progress)

        duration = float(len(audio)) / float(sample_rate) if sample_rate else 0.0

        if duration < MIN_AUDIO_DURATION_S:
            _log(progress, f"Файл слишком короткий ({duration:.2f} с)")
            raise PipelineError(
                f"Аудио слишком короткое: {duration:.2f} с "
                f"(минимум {MIN_AUDIO_DURATION_S} с)"
            )

        guest_name = self._extract_guest_name(metadata)

        _log(
            progress,
            f"Аудио: {duration:.1f} с, {sample_rate} Гц, "
            f"метаданные: {'есть' if metadata else 'нет'}, "
            f"звонящий: {guest_name or 'не определён'}",
        )

        try:
            if hasattr(self._manager, "ensure_enrollment"):
                self._manager.ensure_enrollment()
        except Exception:
            logger.exception("Failed to ensure enrollment")

        _check_cancel(progress)

        # --- 1. VAD ---
        _stage(progress, "vad", 0.1, "Silero VAD...")
        vad_segments = self._manager.vad().segment(audio, sample_rate, progress)

        _check_cancel(progress)

        if not vad_segments:
            _log(progress, "Речь в файле не обнаружена")
            return self._empty_result(audio_path, duration, metadata)

        _log(progress, f"VAD: {len(vad_segments)} речевых сегментов")

        # --- 2. Speaker ID ---
        _check_cancel(progress)
        _stage(progress, "speaker_id", 0.0, "ECAPA идентификация...")

        try:
            speaker_results = self._manager.speaker_id().identify(
                audio, sample_rate, vad_segments, progress
            )
        except InterruptedError:
            raise
        except Exception:
            logger.exception("Speaker ID failed, using uncertain labels")
            speaker_results = self._uncertain_results(len(vad_segments))

        _check_cancel(progress)

        speaker_results = self._align_results(speaker_results, len(vad_segments))

        confident = sum(
            1 for r in speaker_results if not _safe_get(r, "is_uncertain", True)
        )
        _log(progress, f"Speaker ID: {confident}/{len(speaker_results)} уверенных")

        # --- 3. ASR ---
        _check_cancel(progress)
        _stage(progress, "asr", 0.0, "GigaAM распознавание...")

        asr_segments = self._transcribe_segments(
            audio, sample_rate, vad_segments, speaker_results, progress
        )

        _check_cancel(progress)

        non_empty = sum(
            1 for s in asr_segments if str(_safe_get(s, "text", "") or "").strip()
        )
        _log(progress, f"ASR: {non_empty}/{len(asr_segments)} сегментов с текстом")

        # --- 4. Склейка ---
        _check_cancel(progress)
        _stage(progress, "stitch", 0.0, "Склейка реплик...")

        stitched_text, stitched_segments = self._stitch_segments(
            asr_segments, guest_name
        )

        _log(
            progress,
            f"Склейка: {len(stitched_segments)} реплик, {len(stitched_text)} символов",
        )

        _check_cancel(progress)

        # --- Сохранение ---
        transcript_path = self._save_raw_transcript(
            asr_segments, metadata, audio_path, guest_name
        )
        stitched_path = self._save_stitched(
            transcript_path, stitched_text, metadata, guest_name
        )

        _log(progress, f"Сохранено: {transcript_path.name}")
        _log(progress, f"Сохранено: {stitched_path.name}")

        # --- 5. Анализ ---
        analysis = None
        analysis_path = None

        if run_analysis and stitched_text.strip():
            _check_cancel(progress)
            _stage(progress, "llm", 0.0, "Анализ разговора (LLM)...")

            try:
                with self._llm_session() as llm:
                    analysis_text = self._run_analysis(
                        llm, stitched_text, stitched_path, metadata, progress
                    )

                if analysis_text.strip():
                    analysis_path = self._save_analysis(stitched_path, analysis_text)
                    analysis = SimpleNamespace(
                        raw=analysis_text,
                        transcript_path=stitched_path,
                        analysis_path=analysis_path,
                    )
                    _log(progress, f"Сохранено: {analysis_path.name}")
                else:
                    _log(progress, "LLM вернул пустой анализ")

            except InterruptedError:
                raise
            except Exception as exc:
                logger.exception("LLM analysis failed")
                _log(progress, f"Анализ не выполнен: {exc}")
        else:
            _log(progress, "Анализ пропущен")

        return SimpleNamespace(
            audio_path=audio_path,
            duration=duration,
            metadata=metadata,
            transcript_path=transcript_path,
            stitched_path=stitched_path,
            analysis_path=analysis_path,
            analysis=analysis,
            asr_segments=asr_segments,
            vad_segments=vad_segments,
            speaker_results=speaker_results,
            stitched_segments=stitched_segments,
            stitched_text=stitched_text,
            guest_name=guest_name,
            error=None,
        )

    # ------------------------------------------------------------------
    # Аудио / метаданные
    # ------------------------------------------------------------------

    def _target_sample_rate(self) -> int:
        audio_cfg = _safe_get(self._config, "audio", None)
        vad_cfg = _safe_get(self._config, "vad", None)
        sample_rate = (
            _safe_get(audio_cfg, "sample_rate", None)
            or _safe_get(vad_cfg, "sample_rate", None)
            or 16000
        )
        return int(sample_rate)

    def _load_audio(self, path: Path):
        target_sr = self._target_sample_rate()
        result = decode_audio(path, sample_rate=target_sr)

        if isinstance(result, tuple) and len(result) >= 2:
            return result[0], int(result[1])

        raise PipelineError("Аудиозагрузчик вернул неожиданный формат данных")

    def _parse_metadata(self, audio_path: Path) -> Any:
        try:
            from core.filename_parser import parse_call_filename

            parsed = parse_call_filename(audio_path)
            return SimpleNamespace(
                client_name=_safe_get(parsed, "full_name", ""),
                client_phone_raw=_safe_get(parsed, "phone", ""),
                call_datetime=_safe_get(parsed, "datetime", None),
                source="filename",
            )
        except Exception:
            logger.exception("Failed to parse filename metadata")

        return None

    def _extract_guest_name(self, metadata: Any) -> Optional[str]:
        if metadata is None:
            return None

        name = _safe_get(metadata, "client_name", None)
        if not name:
            name = _safe_get(metadata, "full_name", None)

        name = str(name or "").strip()
        return name or None

    def _get_speaker_labels(self):
        speaker_cfg = _safe_get(self._config, "speaker_id", None)
        operator = _safe_get(speaker_cfg, "operator_label", "Оператор")
        guest = _safe_get(speaker_cfg, "guest_label", "Собеседник")
        uncertain = _safe_get(speaker_cfg, "uncertain_label", "Неопределённо")
        return operator, guest, uncertain

    # ------------------------------------------------------------------
    # Заголовок расшифровки
    # ------------------------------------------------------------------

    def _build_header(self, metadata: Any, guest_name: Optional[str]) -> str:
        lines: List[str] = []

        call_dt = _safe_get(metadata, "call_datetime", None) if metadata else None

        if call_dt is not None:
            try:
                weekday = WEEKDAYS_RU[call_dt.weekday()]
                date_part = call_dt.strftime("%d.%m.%Y")
                time_part = call_dt.strftime("%H:%M")
                lines.append(f"Дата звонка: {date_part} ({weekday})")
                lines.append(f"Время звонка: {time_part}")
            except Exception:
                logger.exception("Failed to format call datetime")

        client_phone = (
            _safe_get(metadata, "client_phone_raw", None) if metadata else None
        )

        if guest_name:
            phone_part = f" ({client_phone})" if client_phone else ""
            lines.append(f"Звонящий: {guest_name}{phone_part}")

        operator_label, guest_label, _ = self._get_speaker_labels()
        second = guest_name or guest_label
        lines.append(f"Участники: {operator_label}, {second}")

        if not lines:
            return ""

        border = "=" * 46
        return f"{border}\n" + "\n".join(lines) + f"\n{border}\n"

    # ------------------------------------------------------------------
    # ASR
    # ------------------------------------------------------------------

    def _transcribe_segments(
        self,
        audio,
        sample_rate: int,
        vad_segments: List[Any],
        speaker_results: List[Any],
        progress: Any,
    ) -> List[Any]:
        asr = self._manager.asr()

        _check_cancel(progress)

        try:
            if hasattr(asr, "warmup"):
                asr.warmup(progress)
            elif hasattr(asr, "_ensure_model"):
                asr._ensure_model()
        except Exception as exc:
            raise PipelineError(f"ASR-модель недоступна: {exc}") from exc

        _check_cancel(progress)

        segments: List[Any] = []
        total = len(vad_segments)
        consecutive_failures = 0
        first_error_logged = False

        for index, (vad, speaker_result) in enumerate(
            zip(vad_segments, speaker_results)
        ):
            # Проверка отмены на каждом сегменте
            _check_cancel(progress)

            _stage(
                progress,
                "asr",
                (index + 1) / max(total, 1),
                f"ASR {index + 1}/{total}",
            )

            start = float(_safe_get(vad, "start", 0.0))
            end = float(_safe_get(vad, "end", start))
            speaker = str(_safe_get(speaker_result, "label", "Неопределённо"))

            a = int(start * sample_rate)
            b = int(end * sample_rate)
            segment_audio = audio[a:b]
            text = ""

            if segment_audio.size >= int(0.2 * sample_rate):
                try:
                    if hasattr(asr, "transcribe_array"):
                        result = asr.transcribe_array(
                            segment_audio, sample_rate=sample_rate
                        )
                    else:
                        result = asr.transcribe(segment_audio)

                    text = _safe_get(result, "text", None)

                    if text is None and isinstance(result, dict):
                        text = result.get("text", "")

                    text = str(text or "").strip()
                    consecutive_failures = 0

                except InterruptedError:
                    raise
                except Exception as exc:
                    consecutive_failures += 1

                    if not first_error_logged:
                        logger.exception(
                            "ASR failed for segment %.1f-%.1f", start, end
                        )
                        first_error_logged = True
                    else:
                        logger.warning(
                            "ASR failed for segment %.1f-%.1f: %s", start, end, exc
                        )

                    if consecutive_failures >= 3:
                        raise PipelineError(
                            f"ASR стабильно падает "
                            f"({consecutive_failures} сегментов подряд)"
                        ) from exc

                    text = ""

            segments.append(
                SimpleNamespace(start=start, end=end, text=text, speaker=speaker)
            )

        return segments

    def _align_results(self, speaker_results: List[Any], count: int) -> List[Any]:
        speaker_results = list(speaker_results)

        if len(speaker_results) < count:
            speaker_results.extend(
                self._uncertain_results(count - len(speaker_results))
            )
        elif len(speaker_results) > count:
            speaker_results = speaker_results[:count]

        return speaker_results

    def _uncertain_results(self, count: int) -> List[Any]:
        return [
            SimpleNamespace(label="Неопределённо", confidence=0.0, is_uncertain=True)
            for _ in range(count)
        ]

    # ------------------------------------------------------------------
    # Склейка
    # ------------------------------------------------------------------

    def _stitch_segments(
        self,
        asr_segments: List[Any],
        guest_name: Optional[str] = None,
    ):
        _, guest_label, _ = self._get_speaker_labels()

        merged: List[SimpleNamespace] = []

        for segment in asr_segments:
            text = str(_safe_get(segment, "text", "") or "").strip()

            if not text:
                continue

            speaker = str(
                _safe_get(segment, "speaker", "Неопределённо") or "Неопределённо"
            )

            if guest_name and speaker == guest_label:
                speaker = guest_name

            start = float(_safe_get(segment, "start", 0.0))
            end = float(_safe_get(segment, "end", start))

            if (
                merged
                and speaker == merged[-1].speaker
                and start - merged[-1].end <= 1.5
            ):
                merged[-1].end = end
                merged[-1].text = f"{merged[-1].text} {text}".strip()
            else:
                merged.append(
                    SimpleNamespace(start=start, end=end, speaker=speaker, text=text)
                )

        lines = [
            f"{_format_timestamp(s.start)} {s.speaker}: {s.text}" for s in merged
        ]

        return "\n".join(lines), merged

    # ------------------------------------------------------------------
    # LLM
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def _llm_session(self):
        if hasattr(self._manager, "llm_session"):
            with self._manager.llm_session() as llm:
                yield llm
        else:
            yield self._manager.llm()

    def _load_prompt(self, filename: str, default: str) -> str:
        candidates = [
            Path(__file__).resolve().parents[1] / "llm" / "prompts" / filename,
            Path("core") / "llm" / "prompts" / filename,
        ]

        for candidate in candidates:
            try:
                if candidate.exists():
                    return candidate.read_text(encoding="utf-8").strip()
            except Exception:
                logger.exception("Failed to read prompt: %s", candidate)

        return default

    def _run_analysis(
        self,
        llm: Any,
        stitched_text: str,
        stitched_path: Path,
        metadata: Any,
        progress: Any,
    ) -> str:
        system_prompt = self._load_prompt(
            "conversation_analysis.txt",
            "Ты — аналитик телефонных переговоров. Отвечай на русском.",
        )
        user_template = self._load_prompt(
            "user_template.txt",
            "Стенограмма разговора:\n{transcript}\n\nПроанализируй стенограмму.",
        )

        system_prompt = system_prompt.replace(
            "{transcript}",
            "Стенограмма разговора находится в сообщении пользователя.",
        )

        if "{transcript}" in user_template:
            user_prompt = user_template.replace("{transcript}", stitched_text)
        else:
            user_prompt = f"{user_template}\n\n{stitched_text}"

        cancel_token = None
        if progress is not None:
            cancel_token = getattr(progress, "_cancel_token", None)
            if cancel_token is None:
                cancel_token = getattr(progress, "cancel_token", None)

        _check_cancel(progress)

        if hasattr(llm, "analyze") and not hasattr(llm, "generate_text"):
            analysis = llm.analyze(
                stitched_text,
                progress,
                transcript_path=stitched_path,
                metadata=metadata,
            )
            raw = _safe_get(analysis, "raw", None)
            return str(raw if raw is not None else analysis)

        if hasattr(llm, "generate_text"):
            return str(llm.generate_text(
                system_prompt, user_prompt, cancel_token=cancel_token
            ))

        if hasattr(llm, "generate"):
            result = llm.generate(
                system_prompt, user_prompt, cancel_token=cancel_token
            )
            return str(_safe_get(result, "text", result))

        if callable(llm):
            return str(llm(system_prompt, user_prompt))

        raise PipelineError("LLM-сервис не поддерживает генерацию текста")

    # ------------------------------------------------------------------
    # Сохранение результатов
    # ------------------------------------------------------------------

    def _output_dir(self) -> Path:
        paths_cfg = _safe_get(self._config, "paths", None)
        output_dir = (
            _safe_get(paths_cfg, "output_dir", None)
            or _safe_get(self._config, "output_dir", None)
            or "output"
        )
        path = Path(str(output_dir)).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _make_output_base(self, metadata: Any, audio_path: Path) -> str:
        parts: List[str] = []

        name = _safe_get(metadata, "client_name", None) or _safe_get(
            metadata, "full_name", None
        )
        phone = _safe_get(metadata, "client_phone_raw", None) or _safe_get(
            metadata, "phone", None
        )

        if name:
            parts.append(str(name))
        if phone:
            parts.append(str(phone))
        if not parts:
            parts.append(audio_path.stem)

        return _sanitize_filename("_".join(parts))

    def _save_raw_transcript(
        self,
        asr_segments: List[Any],
        metadata: Any,
        audio_path: Path,
        guest_name: Optional[str],
    ) -> Path:
        output_dir = self._output_dir()
        timestamp = time.strftime("%Y%m%d%H%M%S")
        base = self._make_output_base(metadata, audio_path)

        path = output_dir / f"{base}_{timestamp}_transcript.txt"

        _, guest_label, _ = self._get_speaker_labels()

        lines: List[str] = []

        header = self._build_header(metadata, guest_name)
        if header:
            lines.append(header)

        for segment in asr_segments:
            speaker = _safe_get(segment, "speaker", None) or "Неопределённо"

            if guest_name and speaker == guest_label:
                speaker = guest_name

            start = float(_safe_get(segment, "start", 0.0))
            text = str(_safe_get(segment, "text", "") or "").strip()

            lines.append(f"{_format_timestamp(start)} {speaker}: {text}")

        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    def _save_stitched(
        self,
        transcript_path: Path,
        stitched_text: str,
        metadata: Any,
        guest_name: Optional[str],
    ) -> Path:
        transcript_path = Path(transcript_path)

        stitched_path = transcript_path.with_name(
            transcript_path.stem.replace("_transcript", "") + "_stitched.txt"
        )

        header = self._build_header(metadata, guest_name)
        content = (header + "\n" + stitched_text) if header else stitched_text

        stitched_path.write_text(content, encoding="utf-8")
        return stitched_path

    def _save_analysis(self, stitched_path: Path, analysis_text: str) -> Path:
        stitched_path = Path(stitched_path)

        analysis_path = stitched_path.with_name(
            stitched_path.stem.replace("_stitched", "") + "_analysis.txt"
        )

        analysis_path.write_text(analysis_text, encoding="utf-8")
        return analysis_path

    # ------------------------------------------------------------------
    # Пустой результат
    # ------------------------------------------------------------------

    def _empty_result(self, audio_path: Path, duration: float, metadata: Any) -> Any:
        return SimpleNamespace(
            audio_path=audio_path,
            duration=duration,
            metadata=metadata,
            transcript_path=None,
            stitched_path=None,
            analysis_path=None,
            analysis=None,
            asr_segments=[],
            vad_segments=[],
            speaker_results=[],
            stitched_segments=[],
            stitched_text="",
            guest_name=self._extract_guest_name(metadata),
            error="Речь в файле не обнаружена",
        )