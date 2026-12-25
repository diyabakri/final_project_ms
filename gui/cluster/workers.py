"""Non-blocking QThreadPool and dedicated QThread workers for SSH/Slurm/SFTP operations."""

from __future__ import annotations

import time
from collections.abc import Callable

from PyQt6.QtCore import QObject, QRunnable, QThread, pyqtSignal


class ClusterWorkerSignals(QObject):
    succeeded = pyqtSignal(str, object)  # (operation_name, payload)
    failed = pyqtSignal(str, str)  # (operation_name, error_message)


class ClusterWorker(QRunnable):
    """Runs a single SlurmService operation off the Qt event loop."""

    def __init__(self, op_name: str, fn: Callable[[], object]) -> None:
        super().__init__()
        self.op_name = op_name
        self._fn = fn
        self.signals = ClusterWorkerSignals()

    def run(self) -> None:
        try:
            result = self._fn()
            self.signals.succeeded.emit(self.op_name, result)
        except Exception as exc:
            self.signals.failed.emit(self.op_name, str(exc))


class TransferThread(QThread):
    """Dedicated OS thread for SFTP upload/download with throttled progress signals."""

    progress = pyqtSignal(str, int, int, str)  # (op_name, transferred_bytes, total_bytes, label)
    succeeded = pyqtSignal(str, object)
    failed = pyqtSignal(str, str)

    def __init__(
        self,
        op_name: str,
        fn: Callable[[Callable[[int, int, str], None]], object],
        *,
        min_interval_s: float = 0.05,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.op_name = op_name
        self._fn = fn
        self._min_interval_s = min_interval_s
        self._last_emit = 0.0
        self._last_pct = -1
        self._last_label = ""

    def _emit_progress(self, transferred: int, total: int, label: str) -> None:
        now = time.monotonic()
        pct = int((transferred * 100) / total) if total > 0 else -1
        # Emit immediately on completion, label change, >=1% step, or interval elapsed.
        is_done = total > 0 and transferred >= total
        if (
            not is_done
            and label == self._last_label
            and pct == self._last_pct
            and (now - self._last_emit) < self._min_interval_s
        ):
            return
        self._last_emit = now
        self._last_pct = pct
        self._last_label = label
        self.progress.emit(self.op_name, transferred, total, label)

    def run(self) -> None:
        try:
            result = self._fn(self._emit_progress)
            self.succeeded.emit(self.op_name, result)
        except Exception as exc:
            self.failed.emit(self.op_name, str(exc))
