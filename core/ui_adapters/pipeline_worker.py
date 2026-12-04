"""Qt-адаптер: запускает ConversationService в QThread, эмитит сигналы."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from PySide6.QtCore import QObject, QThread, Signal

from core.progress import CancelToken, ProgressReporter

logger = logging.getLogger(__name__)


class PipelineWorker(QObject):
    """Запускает ConversationService.process() в отдельном потоке."""

    stage_changed = Signal(str, float, str)
    log_message = Signal(str)
    finished = Signal(object)
    error = Signal(str)

    def __init__(self, service: Any, config: Any, parent=None):
        super().__init__(parent)
        self._service = service
        self._config = config

        self._thread: Optional[QThread] = None
        self._cancel_token = CancelToken()
        self._progress = ProgressReporter(self._cancel_token)

        self._audio_path: Optional[Path] = None
        self._run_analysis: bool = True

        self._progress.set_callbacks(
            stage_cb=self._on_stage,
            log_cb=self._on_log,
        )

    # ------------------------------------------------------------------
    # Прокси прогресса в сигналы
    # ------------------------------------------------------------------

    def _on_stage(self, stage: str, value: float, message: str) -> None:
        self.stage_changed.emit(stage, value, message)

    def _on_log(self, message: str) -> None:
        self.log_message.emit(message)

    # ------------------------------------------------------------------
    # Запуск / отмена
    # ------------------------------------------------------------------

    def start(self, audio_path: Path, run_analysis: bool = True) -> None:
        if self._thread is not None and self._thread.isRunning():
            logger.warning("Pipeline already running, ignoring start()")
            return

        self._audio_path = Path(audio_path)
        self._run_analysis = run_analysis
        self._cancel_token.reset()

        self._thread = QThread()
        self.moveToThread(self._thread)

        # ВАЖНО: метод, а не лямбда — иначе работа выполнится в главном потоке.
        self._thread.started.connect(self._run)

        self.finished.connect(self._thread.quit)
        self.error.connect(self._thread.quit)
        self._thread.finished.connect(self._thread.deleteLater)

        self._thread.start()

    def _run(self) -> None:
        try:
            result = self._service.process(
                self._audio_path,
                progress=self._progress,
                run_analysis=self._run_analysis,
            )
            self.finished.emit(result)
        except InterruptedError:
            self.error.emit("Отменено пользователем")
        except Exception as exc:
            logger.exception("Pipeline failed")
            self.error.emit(str(exc))
        finally:
            if self._thread is not None:
                self._thread.quit()

    def request_cancel(self) -> None:
        self._cancel_token.cancel()

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.isRunning()