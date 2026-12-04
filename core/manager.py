from __future__ import annotations

import contextlib
import gc
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


class ModelManager:
    """
    Lazy services + memory policy 'one heavy model in RAM'.

    Key fix: EnrollmentService works with the SAME EcapaService instance
    that ConversationService uses (via providers), so the enrollment
    actually reaches speaker identification.
    """

    def __init__(self, config: Any = None):
        self._config = config

        self._vad = None
        self._speaker_id = None
        self._enrollment = None
        self._asr = None
        self._llm = None
        self._prompts = None

    # ------------------------------------------------------------------
    # Services (lazy)
    # ------------------------------------------------------------------

    def vad(self):
        if self._vad is None:
            from core.vad.silero import SileroVadService

            self._vad = SileroVadService(self._config)

        return self._vad

    def speaker_id(self):
        if self._speaker_id is None:
            from core.speaker_id.ecapa import EcapaService

            self._speaker_id = EcapaService(self._config)

        return self._speaker_id

    def enrollment(self):
        if self._enrollment is None:
            from core.speaker_id.enrollment import EnrollmentService

            self._enrollment = EnrollmentService(
                self._config,
                ecapa_provider=self.speaker_id,
                vad_provider=self.vad,
            )

        return self._enrollment

    def asr(self):
        if self._asr is None:
            from core.asr.gigaam import GigaAMService

            self._asr = GigaAMService(self._config)

        return self._asr

    def llm(self):
        if self._llm is None:
            from core.llm.qwen_llm import QwenLLMService

            self._llm = QwenLLMService(self._config)

        return self._llm

    def prompts(self):
        if self._prompts is None:
            try:
                from core.prompts import PromptService

                self._prompts = PromptService(
                    self._config.system_prompt_file,
                    self._config.stitching_prompt_file,
                    self._config.user_prompt_file,
                )
            except Exception:
                logger.exception("PromptService unavailable")
                self._prompts = None

        return self._prompts

    # ------------------------------------------------------------------
    # Enrollment helper
    # ------------------------------------------------------------------

    def ensure_enrollment(self) -> bool:
        try:
            return self.enrollment().apply_to(self.speaker_id())
        except Exception:
            logger.exception("Failed to apply enrollment profile")
            return False

    # ------------------------------------------------------------------
    # Sessions / memory policy
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def llm_session(self):
        self.unload_asr()
        gc.collect()

        try:
            yield self.llm()
        finally:
            auto_unload = False

            try:
                auto_unload = bool(self._config.llm.auto_unload_after)
            except Exception:
                pass

            if auto_unload:
                logger.info("Auto-unloading LLM after session")
                self.unload_llm()

    @contextlib.contextmanager
    def asr_session(self):
        self.unload_llm()
        gc.collect()

        try:
            yield self.asr()
        finally:
            logger.debug("ASR session ended")

    # ------------------------------------------------------------------
    # Unload
    # ------------------------------------------------------------------

    def _safe_unload(self, service: Any) -> None:
        if service is None:
            return

        unload = getattr(service, "unload", None)

        if callable(unload):
            try:
                unload()
            except Exception as exc:
                logger.warning("Unload failed: %s", exc)

    def unload_asr(self) -> None:
        if self._asr is not None:
            logger.info("Unloading ASR")
            self._safe_unload(self._asr)
            self._asr = None

    def unload_vad(self) -> None:
        if self._vad is not None:
            self._safe_unload(self._vad)
            self._vad = None

    def unload_speaker_id(self) -> None:
        if self._speaker_id is not None:
            self._safe_unload(self._speaker_id)
            self._speaker_id = None

    def unload_llm(self) -> None:
        if self._llm is not None:
            self._safe_unload(self._llm)
            self._llm = None
            gc.collect()

    def unload_all(self) -> None:
        logger.info("Unloading all models")
        self.unload_vad()
        self.unload_speaker_id()
        self.unload_asr()
        self.unload_llm()
        gc.collect()

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def stats(self) -> dict:
        model_path = None

        try:
            model_path = str(self._config.llm.model_path)
        except Exception:
            pass

        return {
            "vad_loaded": self._vad is not None,
            "speaker_id_loaded": self._speaker_id is not None,
            "asr_loaded": self._asr is not None,
            "llm_loaded": self._llm is not None,
            "llm_model": model_path if self._llm else None,
        }