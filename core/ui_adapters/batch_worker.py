"""Пакетная обработка нескольких аудиофайлов в одном QThread."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, List, Optional

from PySide6.QtCore import QObject, QThread, Signal

from core.progress import CancelToken

logger = logging.getLogger(__name__)


class _FileProgress:
    """ProgressReporter для одного файла внутри пачки.

    Транслирует stage/log в сигналы BatchWorker с индексом файла.
    """

    def __init__(self, worker: "BatchWorker", index: int, cancel_token: CancelToken):
        self._worker = worker
        self._index = index
        self._cancel_token = cancel_token

    def stage(self, stage: str, value: float, message: str = "") -> None:
        self._worker.file_progress.emit(self._index, stage, value, message)

    def log(self, message: str) -> None:
        self._worker.file_progress.emit(self._index, "log", -1.0, message)

    def cancelled(self) -> bool:
        return self._cancel_token.is_cancelled()

    def is_cancelled(self) -> bool:
        return self.cancelled()


class BatchWorker(QObject):
    """Гоняет ConversationService.process() по очереди файлов."""

    file_started = Signal(int, str)               # index, имя файла
    file_progress = Signal(int, str, float, str)  # index, stage, value, message
    file_finished = Signal(int, object)           # index, result
    file_error = Signal(int, str)                 # index, текст ошибки
    batch_finished = Signal(int, int)             # done_count, total

    def __init__(self, service: Any, file_paths: List[Path], parent=None):
        super().__init__(parent)
        self._service = service
        self._files = [Path(p) for p in file_paths]
        self._thread: Optional[QThread] = None
        self._cancel_token = CancelToken()

    def start(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            logger.warning("Batch already running")
            return

        self._cancel_token.reset()
        self._thread = QThread()
        self.moveToThread(self._thread)

        self._thread.started.connect(self._run)
        self.batch_finished.connect(self._thread.quit)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.finished.connect(self.deleteLater)

        self._thread.start()

    def _run(self) -> None:
        total = len(self._files)
        done = 0

        for index, path in enumerate(self._files):
            if self._cancel_token.is_cancelled():
                break

            self.file_started.emit(index, path.stem)
            progress = _FileProgress(self, index, self._cancel_token)

            try:
                result = self._service.process(
                    path,
                    progress=progress,
                    run_analysis=True,
                )

                error = getattr(result, "error", None)
                if error:
                    self.file_error.emit(index, str(error))
                else:
                    self.file_finished.emit(index, result)
                    done += 1

            except InterruptedError:
                self.file_error.emit(index, "Отменено пользователем")
                break

            except Exception as exc:
                logger.exception("Batch file failed: %s", path)
                self.file_error.emit(index, str(exc))
                # продолжаем со следующим файлом

        self.batch_finished.emit(done, total)

    def request_cancel(self) -> None:
        self._cancel_token.cancel()

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.isRunning()