from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

logger = logging.getLogger(__name__)


READING_TEXT = (
    "«Здравствуйте, меня зовут владелец приложения. "
    "Я звоню вам по поводу нашего оборудования — центробежных "
    "насосов и сепараторов. Сегодня обсудим условия поставки, "
    "сроки и стоимость. Пожалуйста, уточните адрес доставки "
    "и контактное лицо на вашей стороне.»"
)


class _EnrollWorker(QObject):
    finished = Signal(object)
    error = Signal(str)
    status = Signal(str)

    def __init__(
        self,
        enrollment,
        mode: str,
        source_path: Optional[Path] = None,
        profile_name: Optional[str] = None,
        duration_s: float = 25.0,
    ):
        super().__init__()
        self._enrollment = enrollment
        self._mode = mode
        self._source_path = source_path
        self._profile_name = profile_name
        self._duration_s = duration_s

    def run(self) -> None:
        try:
            if self._mode == "mic":
                self.status.emit("Запись с микрофона... Говорите сейчас.")
                source = self._enrollment.record_from_microphone(
                    duration_s=self._duration_s,
                    sample_rate=16000,
                )
            else:
                source = self._source_path

            self.status.emit("Построение эталона (VAD + ECAPA)...")
            profile = self._enrollment.build_profile(
                source,
                profile_name=self._profile_name,
            )

            self.finished.emit(profile)

        except Exception as exc:
            logger.exception("Enrollment failed")
            self.error.emit(str(exc))


class EnrollmentDialog(QDialog):
    """
    Working enrollment dialog.

    Primary path: enrollment from a real call file (same acoustic domain).
    Secondary path: microphone recording.
    Uses manager.enrollment() -> shared EcapaService.
    """

    def __init__(self, manager, parent=None):
        super().__init__(parent)
        self._manager = manager
        self._thread: Optional[QThread] = None
        self._worker: Optional[_EnrollWorker] = None
        self._running = False

        self.setWindowTitle("Запись голосового эталона")
        self.setMinimumSize(560, 420)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel(
            "<h3>Голосовой эталон владельца</h3>"
            "<p>Лучший вариант — фрагмент реального звонка, записанного тем же "
            "устройством: так акустика эталона совпадает с акустикой звонков.</p>"
        ))

        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Имя профиля:"))
        self.name_edit = QLineEdit("owner")
        name_row.addWidget(self.name_edit)
        layout.addLayout(name_row)

        self.file_btn = QPushButton("📁 Эталон из файла звонка (рекомендуется)")
        self.file_btn.clicked.connect(self._on_from_file)
        layout.addWidget(self.file_btn)

        text = QLabel(READING_TEXT)
        text.setWordWrap(True)
        text.setStyleSheet("padding: 12px; background: #f0f0f0;")
        layout.addWidget(text)

        self.mic_btn = QPushButton("🎤 Записать с микрофона (25 секунд)")
        self.mic_btn.clicked.connect(self._on_from_mic)
        layout.addWidget(self.mic_btn)

        self.status = QLabel("Готов")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        close_row = QHBoxLayout()
        close_row.addStretch()
        self.close_btn = QPushButton("Закрыть")
        self.close_btn.clicked.connect(self.reject)
        close_row.addWidget(self.close_btn)
        layout.addLayout(close_row)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _on_from_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите файл звонка с вашим голосом",
            "",
            "Аудио (*.m4a *.mp3 *.wav *.aac *.amr *.ogg *.flac);;Все файлы (*)",
        )

        if not path:
            return

        self._start_worker("file", source_path=Path(path))

    def _on_from_mic(self) -> None:
        self._start_worker("mic")

    def _start_worker(
        self,
        mode: str,
        source_path: Optional[Path] = None,
    ) -> None:
        if self._running:
            return

        name = self.name_edit.text().strip() or "owner"

        self._running = True
        self.file_btn.setEnabled(False)
        self.mic_btn.setEnabled(False)
        self.name_edit.setEnabled(False)
        self.status.setText("Работаю...")

        self._thread = QThread()
        self._worker = _EnrollWorker(
            enrollment=self._manager.enrollment(),
            mode=mode,
            source_path=source_path,
            profile_name=name,
        )
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.status.connect(self.status.setText)
        self._worker.finished.connect(self._on_done)
        self._worker.error.connect(self._on_error)
        self._worker.finished.connect(self._thread.quit)
        self._worker.error.connect(self._thread.quit)
        self._thread.finished.connect(self._thread.deleteLater)

        self._thread.start()

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    def _finish_running(self) -> None:
        self._running = False
        self.file_btn.setEnabled(True)
        self.mic_btn.setEnabled(True)
        self.name_edit.setEnabled(True)
        self._thread = None
        self._worker = None

    def _on_done(self, profile) -> None:
        self._finish_running()

        try:
            self._manager.ensure_enrollment()
        except Exception:
            logger.exception("Failed to re-apply enrollment")

        name = getattr(profile, "name", "owner")
        self.status.setText(f"Эталон готов: {name}")

        QMessageBox.information(
            self,
            "Эталон записан",
            f"Голосовой эталон «{name}» сохранён и активен.\n"
            "Теперь можно расшифровывать звонки.",
        )
        self.accept()

    def _on_error(self, message: str) -> None:
        self._finish_running()
        self.status.setText("Ошибка")

        QMessageBox.warning(self, "Ошибка записи эталона", message)

    # ------------------------------------------------------------------
    # Close safety
    # ------------------------------------------------------------------

    def closeEvent(self, event) -> None:
        if self._running:
            self.status.setText("Идёт построение эталона — дождитесь завершения.")
            event.ignore()
            return

        event.accept()