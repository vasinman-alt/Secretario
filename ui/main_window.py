"""Главное окно Secretario.

Пакетная обработка: очередь файлов -> BatchWorker -> вкладки с анализом.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.config import load_config_safe
from core.manager import ModelManager
from core.services.conversation_service import ConversationService
from core.ui_adapters.batch_worker import BatchWorker
from ui.enrollment_dialog import EnrollmentDialog

logger = logging.getLogger(__name__)

WEEKDAYS_RU = [
    "понедельник", "вторник", "среда", "четверг",
    "пятница", "суббота", "воскресенье",
]


class MainWindow(QMainWindow):
    def __init__(self, config=None):
        super().__init__()

        self._config = config or load_config_safe("config.json")
        self._manager = ModelManager(self._config)
        self._service = ConversationService(self._manager, self._config)

        self._worker: Optional[BatchWorker] = None
        self._selected_files: List[Path] = []
        self._batch_total = 0

        self.setWindowTitle("Secretario")
        self.setMinimumSize(950, 720)

        self._build_ui()
        self._refresh_enrollment_status()
        self._refresh_llm_models()

    # ===================== UI =====================

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # --- Очередь файлов ---
        layout.addWidget(QLabel("Файлы для обработки:"))
        self.file_list = QListWidget()
        self.file_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.file_list.setMaximumHeight(130)
        layout.addWidget(self.file_list)

        fl_row = QHBoxLayout()
        add_btn = QPushButton("📁 Добавить файлы...")
        add_btn.clicked.connect(self._add_files)
        fl_row.addWidget(add_btn)

        remove_btn = QPushButton("🗑 Убрать выбранные")
        remove_btn.clicked.connect(self._remove_selected)
        fl_row.addWidget(remove_btn)

        clear_btn = QPushButton("✖ Очистить")
        clear_btn.clicked.connect(self._clear_files)
        fl_row.addWidget(clear_btn)

        self.files_count = QLabel("Выбрано: 0")
        fl_row.addWidget(self.files_count)
        fl_row.addStretch()
        layout.addLayout(fl_row)

        # --- Enrollment ---
        enr_row = QHBoxLayout()
        enr_row.addWidget(QLabel("Голосовой профиль:"))
        self.enrollment_status = QLabel("не записан")
        self.enrollment_status.setStyleSheet("color: #a33;")
        enr_row.addWidget(self.enrollment_status)
        self.enrollment_btn = QPushButton("🎤 Записать эталон")
        self.enrollment_btn.clicked.connect(self._start_enrollment)
        enr_row.addWidget(self.enrollment_btn)
        enr_row.addStretch()
        layout.addLayout(enr_row)

        # --- Действия ---
        action_row = QHBoxLayout()
        self.transcribe_btn = QPushButton("▶ Расшифровать")
        self.transcribe_btn.clicked.connect(self._start_pipeline)
        action_row.addWidget(self.transcribe_btn)

        self.cancel_btn = QPushButton("⏹ Отмена")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel)
        action_row.addWidget(self.cancel_btn)

        self.analyze_only_btn = QPushButton("Только анализ TXT")
        self.analyze_only_btn.clicked.connect(self._start_analysis_only)
        action_row.addWidget(self.analyze_only_btn)

        action_row.addStretch()
        layout.addLayout(action_row)

        # --- Прогресс ---
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self.stage_label = QLabel("Статус: готов")
        layout.addWidget(self.stage_label)

        # --- Лог ---
        layout.addWidget(QLabel("Лог:"))
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(140)
        layout.addWidget(self.log)

        # --- Результаты (вкладки) ---
        res_row = QHBoxLayout()
        res_row.addWidget(QLabel("Результаты:"))
        open_out_btn = QPushButton("📂 Открыть папку вывода")
        open_out_btn.clicked.connect(self._open_output_dir)
        res_row.addWidget(open_out_btn)
        res_row.addStretch()
        layout.addLayout(res_row)

        self.tabs = QTabWidget()
        self.tabs.setTabsClosable(True)
        self.tabs.tabCloseRequested.connect(self._close_tab)
        layout.addWidget(self.tabs, stretch=1)

        # --- LLM / конфиг ---
        llm_row = QHBoxLayout()
        llm_row.addWidget(QLabel("LLM модель:"))
        self.llm_combo = __import__("PySide6.QtWidgets", fromlist=["QComboBox"]).QComboBox()
        llm_row.addWidget(self.llm_combo)

        self.reload_prompts_btn = QPushButton("🔄 Промпты")
        self.reload_prompts_btn.clicked.connect(self._reload_prompt)
        llm_row.addWidget(self.reload_prompts_btn)

        self.save_config_btn = QPushButton("💾 Сохранить")
        self.save_config_btn.clicked.connect(self._save_config)
        llm_row.addWidget(self.save_config_btn)
        llm_row.addStretch()
        layout.addLayout(llm_row)

        self.llm_combo.currentIndexChanged.connect(self._on_llm_change)

    # ===================== Очередь файлов =====================

    def _add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Выберите аудиофайлы", "",
            "Аудиофайлы (*.m4a *.mp3 *.wav *.aac *.amr *.ogg *.flac);;Все файлы (*)",
        )
        if not paths:
            return

        for p in paths:
            path = Path(p)
            if path not in self._selected_files:
                self._selected_files.append(path)
                self.file_list.addItem(path.name)

        self._update_files_count()

    def _remove_selected(self) -> None:
        for item in self.file_list.selectedItems():
            row = self.file_list.row(item)
            self.file_list.takeItem(row)
            if 0 <= row < len(self._selected_files):
                self._selected_files.pop(row)
        self._update_files_count()

    def _clear_files(self) -> None:
        self.file_list.clear()
        self._selected_files = []
        self._update_files_count()

    def _update_files_count(self) -> None:
        self.files_count.setText(f"Выбрано: {len(self._selected_files)}")

    # ===================== Enrollment / LLM =====================

    def _refresh_enrollment_status(self) -> None:
        try:
            if self._manager.enrollment().has_profile():
                self.enrollment_status.setText("✓ записан")
                self.enrollment_status.setStyleSheet("color: #3a3;")
            else:
                self.enrollment_status.setText("не записан")
                self.enrollment_status.setStyleSheet("color: #a33;")
        except Exception:
            self.enrollment_status.setText("ошибка")
            self.enrollment_status.setStyleSheet("color: #a33;")

    def _is_enrolled(self) -> bool:
        try:
            return self._manager.enrollment().has_profile()
        except Exception:
            return False

    def _start_enrollment(self) -> None:
        dialog = EnrollmentDialog(self._manager, parent=self)
        if dialog.exec():
            self._refresh_enrollment_status()
            self._log("Голосовой профиль записан")

    def _refresh_llm_models(self) -> None:
        self.llm_combo.blockSignals(True)
        try:
            self.llm_combo.clear()
            models = self._manager.llm().list_available_models()
            if not models:
                self.llm_combo.addItem("Нет GGUF моделей", None)
                return
            for m in models:
                self.llm_combo.addItem(f"{m['name']} ({m['size_mb']} МБ)", m["path"])
            current = str(self._config.llm.model_path or "")
            if current:
                idx = self.llm_combo.findData(current)
                if idx >= 0:
                    self.llm_combo.setCurrentIndex(idx)
        except Exception as e:
            logger.exception("Failed to refresh LLM models")
            self.llm_combo.addItem(f"Ошибка: {e}", None)
        finally:
            self.llm_combo.blockSignals(False)

    def _on_llm_change(self, _idx: int) -> None:
        path = self.llm_combo.currentData()
        if path:
            self._config.llm.model_path = path
            self._manager.llm().unload()
            self._log(f"LLM модель: {self.llm_combo.currentText()}")

    def _reload_prompt(self) -> None:
        prompts = self._manager.prompts()
        if prompts and hasattr(prompts, "reload"):
            prompts.reload()
        self._log("Промпты перезагружены")

    def _save_config(self) -> None:
        try:
            self._config.save()
            self._log("Настройки сохранены в config.json")
        except Exception as e:
            QMessageBox.warning(self, "Ошибка", f"Не удалось сохранить: {e}")

    # ===================== Запуск пачки =====================

    def _start_pipeline(self) -> None:
        if not self._selected_files:
            QMessageBox.warning(self, "Ошибка", "Добавьте хотя бы один аудиофайл")
            return

        if not self._is_enrolled():
            QMessageBox.warning(self, "Ошибка", "Сначала запишите голосовой эталон")
            return

        self._batch_total = len(self._selected_files)
        self._set_running(True)
        self.log.clear()
        self._log(f"Запуск пачки: {self._batch_total} файл(ов)")

        self._worker = BatchWorker(self._service, self._selected_files)
        self._worker.file_started.connect(self._on_file_started)
        self._worker.file_progress.connect(self._on_file_progress)
        self._worker.file_finished.connect(self._on_file_finished)
        self._worker.file_error.connect(self._on_file_error)
        self._worker.batch_finished.connect(self._on_batch_finished)
        self._worker.start()

    def _cancel(self) -> None:
        if self._worker and self._worker.is_running():
            self._log("Запрошена отмена пачки...")
            self._worker.request_cancel()
            self.cancel_btn.setEnabled(False)
            self.stage_label.setText("Отмена...")

    # ===================== Обработка сигналов =====================

    def _on_file_started(self, index: int, name: str) -> None:
        self._log(f"--- Файл {index + 1}/{self._batch_total}: {name} ---")

    def _on_file_progress(self, index: int, stage: str, value: float, message: str) -> None:
        if stage == "log":
            if message:
                self.log.append(message)
            return

        name = (
            self._selected_files[index].stem
            if index < len(self._selected_files) else ""
        )
        self.stage_label.setText(
            f"Файл {index + 1}/{self._batch_total} • {name} • {stage}: {message}"
        )
        if value >= 0:
            self.progress_bar.setValue(int(value * 100))

    def _on_file_finished(self, index: int, result) -> None:
        name = self._tab_name_for(result, index)
        text = self._build_tab_text(result)
        self._add_tab(name, text)
        self._log(f"Готово: {name}")

    def _on_file_error(self, index: int, message: str) -> None:
        name = (
            self._selected_files[index].stem
            if index < len(self._selected_files) else f"файл {index + 1}"
        )
        tab_name = self._unique_tab_name(f"⚠ {name}")
        self._add_tab(tab_name, f"Ошибка обработки:\n{message}")
        self._log(f"ОШИБКА ({name}): {message}")

    def _on_batch_finished(self, done: int, total: int) -> None:
        self._set_running(False)
        self.progress_bar.setValue(100)
        self.stage_label.setText(f"Готово: {done}/{total} файлов")
        self._log(f"Пачка завершена: {done}/{total}")

    # ===================== Вкладки =====================

    def _tab_name_for(self, result, index: int) -> str:
        base = getattr(result, "guest_name", None)
        if not base and index < len(self._selected_files):
            base = self._selected_files[index].stem
        base = base or f"файл {index + 1}"
        return self._unique_tab_name(base)

    def _unique_tab_name(self, base: str) -> str:
        existing = {self.tabs.tabText(i) for i in range(self.tabs.count())}
        name = base
        n = 2
        while name in existing:
            name = f"{base} ({n})"
            n += 1
        return name

    def _add_tab(self, title: str, text: str) -> None:
        view = QTextEdit()
        view.setReadOnly(True)
        view.setPlainText(text)
        self.tabs.addTab(view, title)
        self.tabs.setCurrentIndex(self.tabs.count() - 1)

    def _close_tab(self, index: int) -> None:
        widget = self.tabs.widget(index)
        self.tabs.removeTab(index)
        if widget is not None:
            widget.deleteLater()

    def _build_tab_text(self, result) -> str:
        lines: List[str] = []
        border = "=" * 46
        lines.append(border)

        md = getattr(result, "metadata", None)
        dt = getattr(md, "call_datetime", None) if md else None
        if dt is not None:
            try:
                wd = WEEKDAYS_RU[dt.weekday()]
                lines.append(f"Дата звонка: {dt.strftime('%d.%m.%Y')} ({wd})")
                lines.append(f"Время звонка: {dt.strftime('%H:%M')}")
            except Exception:
                pass

        gn = getattr(result, "guest_name", None)
        if gn:
            phone = getattr(md, "client_phone_raw", None) if md else None
            lines.append(f"Звонящий: {gn}" + (f" ({phone})" if phone else ""))

        dur = getattr(result, "duration", 0.0) or 0.0
        lines.append(f"Длительность: {dur / 60.0:.1f} мин")

        for label, key in (
            ("Транскрипт", "transcript_path"),
            ("Склейка", "stitched_path"),
            ("Анализ", "analysis_path"),
        ):
            value = getattr(result, key, None)
            if value:
                lines.append(f"{label}: {value}")

        lines.append(border)
        lines.append("")

        analysis = getattr(result, "analysis", None)
        raw = getattr(analysis, "raw", "") if analysis else ""
        lines.append(raw if raw else "(анализ пуст)")

        return "\n".join(lines)

    # ===================== Разное =====================

    def _open_output_dir(self) -> None:
        out = Path(str(self._config.output_dir)).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(out)))

    def _start_analysis_only(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите файл расшифровки", "",
            "Текстовые файлы (*.txt);;Все файлы (*)",
        )
        if not path:
            return

        self._set_running(True)
        self.stage_label.setText("Анализ текста...")

        try:
            text = Path(path).read_text(encoding="utf-8")
            with self._manager.llm_session() as llm:
                system_prompt = "Ты — аналитик телефонных переговоров. Отвечай на русском."
                user_prompt = (
                    f"Стенограмма разговора:\n{text}\n\n"
                    "Проанализируй стенограмму согласно инструкции."
                )
                if hasattr(llm, "generate_text"):
                    result = llm.generate_text(system_prompt, user_prompt)
                else:
                    result = str(llm(system_prompt, user_prompt))

            self._add_tab("Анализ TXT", result)
            self._log("Анализ завершён")

        except InterruptedError:
            self._log("Отменено")
        except Exception as e:
            QMessageBox.warning(self, "Ошибка анализа", str(e))
        finally:
            self._set_running(False)

    def _log(self, msg: str) -> None:
        self.log.append(msg)
        logger.info(msg)

    def _set_running(self, running: bool) -> None:
        self.transcribe_btn.setEnabled(not running and self._is_enrolled())
        self.cancel_btn.setEnabled(running)
        self.analyze_only_btn.setEnabled(not running)
        self.enrollment_btn.setEnabled(not running)

        if running:
            self.progress_bar.setValue(0)
            self.stage_label.setText("Запуск...")

    # ===================== События окна =====================

    def closeEvent(self, event) -> None:
        if self._worker and self._worker.is_running():
            reply = QMessageBox.question(
                self,
                "Обработка идёт",
                "Идёт обработка пачки. Отменить и выйти?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply == QMessageBox.No:
                event.ignore()
                return
            self._worker.request_cancel()

        self._manager.unload_all()
        event.accept()