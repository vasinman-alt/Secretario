"""Прогресс и отмена для конвейера."""
from __future__ import annotations

import threading
from typing import Callable, Optional


class CancelToken:
    """Потокобезопасный флаг отмены."""

    def __init__(self):
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def reset(self) -> None:
        self._event.clear()


class ProgressReporter:
    """Сообщает прогресс конвейера и проверяет отмену."""

    def __init__(self, cancel_token: Optional[CancelToken] = None):
        self._cancel_token = cancel_token or CancelToken()
        self._stage_callback: Optional[Callable] = None
        self._log_callback: Optional[Callable] = None

    @property
    def cancel_token(self) -> CancelToken:
        return self._cancel_token

    def set_callbacks(self, stage_cb=None, log_cb=None) -> None:
        self._stage_callback = stage_cb
        self._log_callback = log_cb

    def stage(self, stage: str, value: float, message: str = "") -> None:
        if self._stage_callback:
            self._stage_callback(stage, value, message)

    def log(self, message: str) -> None:
        if self._log_callback:
            self._log_callback(message)

    def cancelled(self) -> bool:
        return self._cancel_token.is_cancelled()

    def is_cancelled(self) -> bool:
        return self.cancelled()

    def request_cancel(self) -> None:
        self._cancel_token.cancel()


class CallbackProgress(ProgressReporter):
    """Совместимость со старым интерфейсом: колбэки передаются в конструктор."""

    def __init__(self, stage_cb=None, log_cb=None, cancel_token=None):
        super().__init__(cancel_token)
        self.set_callbacks(stage_cb, log_cb)


class ProgressState:
    """Снимок текущего состояния прогресса (для UI)."""

    def __init__(self, stage: str = "", value: float = 0.0, message: str = ""):
        self.stage = stage
        self.value = value
        self.message = message