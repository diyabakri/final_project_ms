"""SFTP remote file browser widget and modal remote path picker."""

from __future__ import annotations

import posixpath
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal

from PyQt6.QtCore import Qt, QThreadPool, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gui.cluster.models import RemoteEntry, format_file_size
from gui.cluster.sftp_service import SftpService
from gui.cluster.workers import ClusterWorker, TransferThread
from gui.models import ValidationError


class SftpBrowserWidget(QWidget):
    """Non-blocking SFTP directory browser supporting upload, download, and path selection."""

    status_message = pyqtSignal(str, str)  # (message, kind)
    log_message = pyqtSignal(str)
    remote_dir_chosen = pyqtSignal(str)
    entry_activated = pyqtSignal(object)  # RemoteEntry (non-dir double-click)

    def __init__(
        self,
        sftp: SftpService,
        *,
        picker_mode: bool = False,
        default_local_dir_fn: Callable[[], Path] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._sftp = sftp
        self._picker_mode = picker_mode
        self._default_local_dir_fn = default_local_dir_fn or (lambda: Path("output/cluster"))
        self._pool = QThreadPool.globalInstance()
        self._in_flight: set[str] = set()
        self._transfer_threads: dict[str, TransferThread] = {}
        self._current_dir = "~"
        self._entries: list[RemoteEntry] = []

        self._build_ui()
        self.set_connected(self._sftp.is_connected())

    @property
    def current_dir(self) -> str:
        return self._current_dir

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        nav = QHBoxLayout()
        nav.setSpacing(8)

        self.up_btn = QPushButton("Up")
        self.up_btn.setObjectName("SecondaryButton")
        self.up_btn.clicked.connect(self.go_up)

        self.home_btn = QPushButton("Home")
        self.home_btn.setObjectName("GhostButton")
        self.home_btn.clicked.connect(lambda: self.navigate_to("~"))

        self.path_edit = QLineEdit("~")
        self.path_edit.setObjectName("PathInput")
        self.path_edit.setPlaceholderText("Remote path (e.g. /scratch/user)")
        self.path_edit.returnPressed.connect(lambda: self.navigate_to(self.path_edit.text()))

        self.go_btn = QPushButton("Refresh")
        self.go_btn.setObjectName("SecondaryButton")
        self.go_btn.clicked.connect(lambda: self.navigate_to(self.path_edit.text()))

        self.mkdir_btn = QPushButton("New Folder")
        self.mkdir_btn.setObjectName("SecondaryButton")
        self.mkdir_btn.clicked.connect(self.create_folder)

        nav.addWidget(self.up_btn)
        nav.addWidget(self.home_btn)
        nav.addWidget(self.path_edit, 1)
        nav.addWidget(self.go_btn)
        nav.addWidget(self.mkdir_btn)
        layout.addLayout(nav)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Name", "Type", "Size", "Modified"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table.cellDoubleClicked.connect(self._on_row_double_clicked)
        layout.addWidget(self.table, 1)

        self.status_lbl = QLabel("Connect to SSH cluster to browse remote files.")
        self.status_lbl.setObjectName("CaptionText")
        layout.addWidget(self.status_lbl)

        if not self._picker_mode:
            actions = QHBoxLayout()
            actions.setSpacing(8)

            self.upload_btn = QPushButton("Upload Files…")
            self.upload_btn.setObjectName("PrimaryButton")
            self.upload_btn.clicked.connect(self.upload_files_dialog)

            self.download_btn = QPushButton("Download Selected…")
            self.download_btn.setObjectName("SecondaryButton")
            self.download_btn.clicked.connect(self.download_selected_dialog)

            self.use_dir_btn = QPushButton("Use as Remote Output Dir")
            self.use_dir_btn.setObjectName("SecondaryButton")
            self.use_dir_btn.clicked.connect(self._emit_chosen_dir)

            actions.addWidget(self.upload_btn)
            actions.addWidget(self.download_btn)
            actions.addWidget(self.use_dir_btn)
            actions.addStretch(1)
            layout.addLayout(actions)

            self.upload_progress_box, self.upload_progress_lbl, self.upload_progress_bar = (
                self._make_progress_row("Upload")
            )
            self.download_progress_box, self.download_progress_lbl, self.download_progress_bar = (
                self._make_progress_row("Download")
            )
            layout.addWidget(self.upload_progress_box)
            layout.addWidget(self.download_progress_box)

    @staticmethod
    def _make_progress_row(kind: str) -> tuple[QWidget, QLabel, QProgressBar]:
        box = QWidget()
        row = QVBoxLayout(box)
        row.setContentsMargins(0, 2, 0, 0)
        row.setSpacing(4)
        lbl = QLabel(f"{kind} idle")
        lbl.setObjectName("CaptionText")
        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setTextVisible(True)
        bar.setFixedHeight(18)
        row.addWidget(lbl)
        row.addWidget(bar)
        box.setVisible(False)
        return box, lbl, bar

    def set_connected(self, connected: bool) -> None:
        controls: list[QWidget] = [
            self.up_btn,
            self.home_btn,
            self.path_edit,
            self.go_btn,
            self.mkdir_btn,
            self.table,
        ]
        if not self._picker_mode:
            self.upload_btn.setEnabled(connected and "upload" not in self._transfer_threads)
            self.download_btn.setEnabled(connected and "download" not in self._transfer_threads)
            self.use_dir_btn.setEnabled(connected)
        for w in controls:
            w.setEnabled(connected)
        if not connected:
            self._entries = []
            self.table.setRowCount(0)
            self.status_lbl.setText("Disconnected.")

    def selected_entry(self) -> RemoteEntry | None:
        row = self.table.currentRow()
        if 0 <= row < len(self._entries):
            return self._entries[row]
        return None

    def selected_or_current_dir(self) -> str:
        entry = self.selected_entry()
        if entry is not None and entry.is_dir:
            return entry.path
        return self._current_dir

    def _run_async(self, op_name: str, fn: Callable[[], object]) -> None:
        if op_name in self._in_flight:
            return
        self._in_flight.add(op_name)
        worker = ClusterWorker(op_name, fn)
        worker.signals.succeeded.connect(self._on_worker_ok)
        worker.signals.failed.connect(self._on_worker_err)
        self._pool.start(worker)

    def _run_transfer(
        self,
        slot: Literal["upload", "download"],
        fn: Callable[[Callable[[int, int, str], None]], object],
        initial_label: str,
    ) -> None:
        if slot in self._transfer_threads:
            return
        box, lbl, bar, btn = self._transfer_widgets(slot)
        btn.setEnabled(False)
        lbl.setText(initial_label)
        bar.setRange(0, 100)
        bar.setValue(0)
        box.setVisible(True)

        thread = TransferThread(slot, fn, parent=self)
        thread.progress.connect(self._on_transfer_progress)
        thread.succeeded.connect(self._on_transfer_ok)
        thread.failed.connect(self._on_transfer_err)
        thread.finished.connect(lambda s=slot, t=thread: self._cleanup_transfer_thread(s, t))
        self._transfer_threads[slot] = thread
        thread.start()

    def _transfer_widgets(
        self, slot: str
    ) -> tuple[QWidget, QLabel, QProgressBar, QPushButton]:
        if slot == "upload":
            return (
                self.upload_progress_box,
                self.upload_progress_lbl,
                self.upload_progress_bar,
                self.upload_btn,
            )
        return (
            self.download_progress_box,
            self.download_progress_lbl,
            self.download_progress_bar,
            self.download_btn,
        )

    def _cleanup_transfer_thread(self, slot: str, thread: TransferThread) -> None:
        if self._transfer_threads.get(slot) is thread:
            self._transfer_threads.pop(slot, None)
        thread.deleteLater()

    def _on_transfer_progress(
        self, slot: str, transferred: int, total: int, filename: str
    ) -> None:
        if self._picker_mode:
            return
        box, lbl, bar, _ = self._transfer_widgets(slot)
        verb = "Uploading" if slot == "upload" else "Downloading"
        box.setVisible(True)
        if total > 0:
            pct = min(100, int((transferred * 100) / total))
            bar.setRange(0, 100)
            bar.setValue(pct)
            lbl.setText(
                f"{verb} {filename}  ·  {pct}% "
                f"({format_file_size(transferred)} / {format_file_size(total)})"
            )
        else:
            bar.setRange(0, 0)
            lbl.setText(f"{verb} {filename}…")

    def _on_transfer_ok(self, slot: str, payload: object) -> None:
        box, lbl, bar, btn = self._transfer_widgets(slot)
        bar.setRange(0, 100)
        bar.setValue(100)
        btn.setEnabled(self._sftp.is_connected())
        if slot == "upload" and isinstance(payload, list):
            msg = f"Uploaded {len(payload)} file(s) to {self._current_dir}"
            lbl.setText(msg)
            self.log_message.emit(f"[SFTP] {msg}")
            self.status_message.emit(msg, "success")
            self.navigate_to(self._current_dir)
        elif slot == "download" and isinstance(payload, Path):
            msg = f"Downloaded file -> {payload}"
            lbl.setText(msg)
            self.log_message.emit(f"[SFTP] {msg}")
            self.status_message.emit(msg, "success")
        elif slot == "download" and isinstance(payload, list):
            msg = f"Downloaded folder ({len(payload)} file(s))"
            lbl.setText(msg)
            self.log_message.emit(f"[SFTP] {msg}")
            self.status_message.emit(msg, "success")
        box.setVisible(True)

    def _on_transfer_err(self, slot: str, error_msg: str) -> None:
        box, lbl, bar, btn = self._transfer_widgets(slot)
        bar.setRange(0, 100)
        bar.setValue(0)
        lbl.setText(f"{slot.title()} failed: {error_msg}")
        btn.setEnabled(self._sftp.is_connected())
        box.setVisible(True)
        self.log_message.emit(f"[SFTP ERROR] {slot}: {error_msg}")
        self.status_message.emit(error_msg, "error")

    def _on_worker_ok(self, op_name: str, payload: object) -> None:
        self._in_flight.discard(op_name)
        if op_name == "list" and isinstance(payload, tuple):
            canonical, entries = payload
            self._populate(str(canonical), entries)
        elif op_name == "mkdir":
            self.log_message.emit(f"[SFTP] Created folder {payload}")
            self.status_message.emit(f"Created remote folder: {payload}", "success")
            self.navigate_to(self._current_dir)

    def _on_worker_err(self, op_name: str, error_msg: str) -> None:
        self._in_flight.discard(op_name)
        self.status_lbl.setText(f"Error: {error_msg}")
        self.log_message.emit(f"[SFTP ERROR] {op_name}: {error_msg}")
        self.status_message.emit(error_msg, "error")

    def _populate(self, canonical: str, entries: list[RemoteEntry]) -> None:
        self._current_dir = canonical
        self._entries = entries
        self.path_edit.setText(canonical)

        self.table.setUpdatesEnabled(False)
        try:
            self.table.setRowCount(len(entries))
            for row, entry in enumerate(entries):
                name_item = QTableWidgetItem(f"{entry.name}/" if entry.is_dir else entry.name)
                type_item = QTableWidgetItem("Folder" if entry.is_dir else "File")
                size_item = QTableWidgetItem("" if entry.is_dir else format_file_size(entry.size))
                size_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                mtime_str = (
                    datetime.fromtimestamp(entry.mtime).strftime("%Y-%m-%d %H:%M")
                    if entry.mtime > 0
                    else ""
                )
                mtime_item = QTableWidgetItem(mtime_str)
                self.table.setItem(row, 0, name_item)
                self.table.setItem(row, 1, type_item)
                self.table.setItem(row, 2, size_item)
                self.table.setItem(row, 3, mtime_item)
        finally:
            self.table.setUpdatesEnabled(True)

        n_dirs = sum(1 for e in entries if e.is_dir)
        n_files = len(entries) - n_dirs
        self.status_lbl.setText(f"{canonical}  ·  {n_dirs} folder(s), {n_files} file(s)")

    def navigate_to(self, remote_dir: str) -> None:
        if not self._sftp.is_connected():
            return
        target = remote_dir.strip() or "~"
        self.status_lbl.setText(f"Loading {target}…")
        self._run_async("list", lambda: self._sftp.list_dir(target))

    def go_up(self) -> None:
        parent = posixpath.dirname(self._current_dir.rstrip("/")) or "/"
        self.navigate_to(parent)

    def _on_row_double_clicked(self, row: int, _col: int) -> None:
        if not (0 <= row < len(self._entries)):
            return
        entry = self._entries[row]
        if entry.is_dir:
            self.navigate_to(entry.path)
        else:
            self.entry_activated.emit(entry)

    def create_folder(self) -> None:
        if not self._sftp.is_connected():
            return
        name, ok = QInputDialog.getText(self, "New Remote Folder", "Folder name:")
        if not ok or not name.strip():
            return
        parent = self._current_dir
        try:
            self._run_async("mkdir", lambda: self._sftp.make_dir(parent, name))
        except ValidationError as exc:
            self.status_message.emit(str(exc), "error")

    def upload_files_dialog(self) -> None:
        if not self._sftp.is_connected():
            return
        files, _ = QFileDialog.getOpenFileNames(self, "Select Local Files to Upload")
        if not files:
            return
        local_paths = [Path(f) for f in files]
        target_dir = self._current_dir
        self._run_transfer(
            "upload",
            lambda cb: self._sftp.upload_files(local_paths, target_dir, progress_cb=cb),
            f"Uploading {len(local_paths)} file(s)…",
        )

    def download_selected_dialog(self) -> None:
        if not self._sftp.is_connected():
            return
        entry = self.selected_entry()
        if entry is None:
            self.status_message.emit("Select a remote file or folder to download.", "error")
            return
        default_dir = self._default_local_dir_fn()
        if entry.is_dir:
            chosen = QFileDialog.getExistingDirectory(
                self, f"Download Folder '{entry.name}' Into", str(default_dir)
            )
            if not chosen:
                return
            target = Path(chosen) / entry.name
            self._run_transfer(
                "download",
                lambda cb: self._sftp.download_dir(entry.path, target, progress_cb=cb),
                f"Downloading folder {entry.name}…",
            )
            return

        default_target = str(default_dir / entry.name)
        chosen, _ = QFileDialog.getSaveFileName(self, "Download Remote File", default_target)
        if not chosen:
            return
        target = Path(chosen)
        self._run_transfer(
            "download",
            lambda cb: self._sftp.download_file(entry.path, target, progress_cb=cb),
            f"Downloading {entry.name}…",
        )

    def _emit_chosen_dir(self) -> None:
        chosen = self.selected_or_current_dir()
        self.remote_dir_chosen.emit(chosen)
        self.status_message.emit(f"Remote Output Dir set to {chosen}", "success")

    def shutdown(self) -> None:
        for thread in list(self._transfer_threads.values()):
            thread.wait(2000)


class RemotePathDialog(QDialog):
    """Modal remote directory or file picker backed by SftpBrowserWidget."""

    def __init__(
        self,
        sftp: SftpService,
        *,
        initial_dir: str = "~",
        mode: Literal["dir", "file"] = "dir",
        title: str = "Choose Remote Directory",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._mode = mode
        self.selected_path = ""
        self.setWindowTitle(title)
        self.resize(720, 460)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self.browser = SftpBrowserWidget(sftp, picker_mode=True, parent=self)
        if mode == "file":
            self.browser.entry_activated.connect(self._accept_file_entry)
        layout.addWidget(self.browser, 1)

        footer = QHBoxLayout()
        footer.setSpacing(8)
        footer.addStretch(1)

        cancel_btn = QPushButton("Cancel")
        cancel_btn.setObjectName("SecondaryButton")
        cancel_btn.clicked.connect(self.reject)

        cta_label = "Select Folder" if mode == "dir" else "Select File"
        self.select_btn = QPushButton(cta_label)
        self.select_btn.setObjectName("PrimaryButton")
        self.select_btn.clicked.connect(self._accept_selection)

        footer.addWidget(cancel_btn)
        footer.addWidget(self.select_btn)
        layout.addLayout(footer)

        self.browser.navigate_to(initial_dir or "~")

    def _accept_file_entry(self, entry: object) -> None:
        if isinstance(entry, RemoteEntry) and not entry.is_dir:
            self.selected_path = entry.path
            self.accept()

    def _accept_selection(self) -> None:
        if self._mode == "dir":
            self.selected_path = self.browser.selected_or_current_dir()
            self.accept()
            return
        entry = self.browser.selected_entry()
        if entry is None or entry.is_dir:
            self.browser.status_lbl.setText("Select a file (double-click folders to open them).")
            return
        self.selected_path = entry.path
        self.accept()
