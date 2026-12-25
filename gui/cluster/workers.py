"""Non-blocking QThreadPool worker for SSH/Slurm operations."""

from __future__ import annotations

from collections.abc import Callable

from PyQt6.QtCore import QObject, QRunnable, pyqtSignal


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
