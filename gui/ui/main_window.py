"""Main application window coordinating the 4-stage simulation pipeline."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt, QThreadPool
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from gui.models import (
    ValidationError,
    build_grain_analysis_configs,
    build_intersections_argv,
    build_mobile_dislocation_config,
    build_polycrystal_config,
)
from gui.ui.cluster_view import ClusterView
from gui.ui.stage_views import (
    GrainAnalysisView,
    IntersectionsView,
    MobileDislocationsView,
    PolycrystalView,
)
from gui.workers import (
    BaseStageWorker,
    GrainAnalysisWorker,
    IntersectionsWorker,
    MobileDislocationWorker,
    PolycrystalWorker,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
THEME_PATH = Path(__file__).resolve().parents[1] / "theme.qss"


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Atom Simulation Pipeline")
        self.setMinimumSize(960, 620)
        self.resize(1120, 740)

        self._pool = QThreadPool.globalInstance()
        self._active_worker: BaseStageWorker | None = None

        self._load_theme()
        self._build_layout()
        self._bind_shortcuts()

    def _load_theme(self) -> None:
        if THEME_PATH.is_file():
            self.setStyleSheet(THEME_PATH.read_text(encoding="utf-8"))

    def _build_layout(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)

        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Left sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setMinimumWidth(230)
        sidebar.setMaximumWidth(260)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(16, 20, 16, 20)
        side_layout.setSpacing(8)

        app_title = QLabel("Atom Pipeline")
        app_title.setObjectName("AppTitle")
        app_sub = QLabel("Polycrystal -> Defects -> GBs -> Dislocations")
        app_sub.setObjectName("CaptionText")
        side_layout.addWidget(app_title)
        side_layout.addWidget(app_sub)
        side_layout.addSpacing(12)

        self._nav_buttons: list[QPushButton] = []
        nav_labels = [
            "1. Polycrystal\n    Generate grains",
            "2. Intersections\n    Insert vacancies & interstitials",
            "3. Grain Analysis\n    Track boundaries & movement",
            "4. Mobile Dislocations\n    Pairwise dump clustering",
            "5. Cluster\n    Slurm SSH & LAMMPS jobs",
        ]
        for idx, text in enumerate(nav_labels):
            btn = QPushButton(text)
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _checked, i=idx: self.select_stage(i))
            side_layout.addWidget(btn)
            self._nav_buttons.append(btn)

        side_layout.addStretch(1)
        hint = QLabel("Shortcuts: Ctrl+1/2/3/4/5 switch tab\nEsc dismisses status banner")
        hint.setObjectName("CaptionText")
        hint.setWordWrap(True)
        side_layout.addWidget(hint)

        # Right workspace
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        # Inline status banner (hidden until needed)
        banner_wrap = QWidget()
        banner_wrap_layout = QVBoxLayout(banner_wrap)
        banner_wrap_layout.setContentsMargins(20, 12, 20, 0)
        banner_wrap_layout.setSpacing(0)

        self._banner = QFrame()
        self._banner.setObjectName("BannerInfo")
        banner_row = QHBoxLayout(self._banner)
        banner_row.setContentsMargins(12, 8, 12, 8)
        banner_row.setSpacing(8)

        self._banner_label = QLabel("")
        self._banner_label.setObjectName("BannerText")
        self._banner_label.setWordWrap(True)
        dismiss_btn = QPushButton("Dismiss")
        dismiss_btn.setObjectName("GhostButton")
        dismiss_btn.clicked.connect(self.hide_banner)

        banner_row.addWidget(self._banner_label, 1)
        banner_row.addWidget(dismiss_btn)
        self._banner.setVisible(False)
        banner_wrap_layout.addWidget(self._banner)
        right_layout.addWidget(banner_wrap)

        # Stage views stack
        self._stack = QStackedWidget()
        self.polycrystal_view = PolycrystalView()
        self.intersections_view = IntersectionsView()
        self.grain_view = GrainAnalysisView()
        self.mobile_disloc_view = MobileDislocationsView()
        self.cluster_view = ClusterView()

        self.polycrystal_view.run_requested.connect(self.trigger_polycrystal_run)
        self.polycrystal_view.handoff_requested.connect(self.handoff_to_intersections)
        self.intersections_view.run_requested.connect(self.trigger_intersections_run)
        self.intersections_view.handoff_requested.connect(self.handoff_to_grain_analysis)
        self.grain_view.run_requested.connect(self.trigger_grain_analysis_run)
        self.grain_view.handoff_requested.connect(self.handoff_to_mobile_dislocations)
        self.mobile_disloc_view.run_requested.connect(self.trigger_mobile_dislocations_run)
        self.cluster_view.status_message.connect(
            lambda msg, kind: self.show_banner(msg, kind=kind)
        )
        self.cluster_view.log_message.connect(self._append_log)

        self._stack.addWidget(self.polycrystal_view)
        self._stack.addWidget(self.intersections_view)
        self._stack.addWidget(self.grain_view)
        self._stack.addWidget(self.mobile_disloc_view)
        self._stack.addWidget(self.cluster_view)
        right_layout.addWidget(self._stack, 1)

        # Bottom execution log drawer
        log_panel = QWidget()
        log_layout = QVBoxLayout(log_panel)
        log_layout.setContentsMargins(20, 8, 20, 16)
        log_layout.setSpacing(8)

        log_header = QHBoxLayout()
        log_title = QLabel("Execution Log")
        log_title.setObjectName("SectionHeader")

        self._progress = QProgressBar()
        self._progress.setRange(0, 0)
        self._progress.setVisible(False)
        self._progress.setFixedWidth(140)

        self._cancel_btn = QPushButton("Cancel Run")
        self._cancel_btn.setObjectName("DestructiveButton")
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.clicked.connect(self._cancel_active)

        clear_log_btn = QPushButton("Clear")
        clear_log_btn.setObjectName("GhostButton")
        clear_log_btn.clicked.connect(lambda: self._log.clear())

        self._toggle_log_btn = QPushButton("Hide Log")
        self._toggle_log_btn.setObjectName("GhostButton")
        self._toggle_log_btn.clicked.connect(self.toggle_execution_log)

        log_header.addWidget(log_title)
        log_header.addSpacing(8)
        log_header.addWidget(self._progress)
        log_header.addStretch(1)
        log_header.addWidget(self._cancel_btn)
        log_header.addWidget(clear_log_btn)
        log_header.addWidget(self._toggle_log_btn)
        log_layout.addLayout(log_header)

        self._log = QPlainTextEdit()
        self._log.setObjectName("LogOutput")
        self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(2000)
        self._log.setMinimumHeight(130)
        self._log.setMaximumHeight(190)
        log_layout.addWidget(self._log)
        right_layout.addWidget(log_panel)

        root.addWidget(sidebar)
        root.addWidget(right, 1)

        self.select_stage(0)

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+1"), self).activated.connect(lambda: self.select_stage(0))
        QShortcut(QKeySequence("Ctrl+2"), self).activated.connect(lambda: self.select_stage(1))
        QShortcut(QKeySequence("Ctrl+3"), self).activated.connect(lambda: self.select_stage(2))
        QShortcut(QKeySequence("Ctrl+4"), self).activated.connect(lambda: self.select_stage(3))
        QShortcut(QKeySequence("Ctrl+5"), self).activated.connect(lambda: self.select_stage(4))
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self).activated.connect(self.hide_banner)

    def closeEvent(self, event) -> None:
        self.cluster_view.shutdown()
        super().closeEvent(event)

    # Navigation & Handoff
    def select_stage(self, index: int) -> None:
        self._stack.setCurrentIndex(index)
        for i, btn in enumerate(self._nav_buttons):
            btn.setChecked(i == index)
        # Collapse local execution log on Cluster tab so job outputs get full height.
        self.set_execution_log_visible(index != self._stack.indexOf(self.cluster_view))

    def set_execution_log_visible(self, visible: bool) -> None:
        self._log.setVisible(visible)
        self._toggle_log_btn.setText("Hide Log" if visible else "Show Log")

    def toggle_execution_log(self) -> None:
        self.set_execution_log_visible(self._log.isHidden())

    def current_stage_index(self) -> int:
        return self._stack.currentIndex()

    def handoff_to_intersections(self, output_path: Path) -> None:
        self.intersections_view.set_input_file(str(output_path))
        self.select_stage(1)
        self.show_banner(f"Loaded Stage 1 output into Stage 2: {output_path}", kind="info")

    def handoff_to_grain_analysis(self, output_path: Path) -> None:
        self.grain_view.files_radio.setChecked(True)
        self.grain_view.add_input_file(str(output_path))
        self.select_stage(2)
        self.show_banner(f"Added Stage 2 output to Stage 3 queue: {output_path}", kind="info")

    def handoff_to_mobile_dislocations(self, output_path: Path) -> None:
        folder = output_path if output_path.is_dir() else output_path.parent
        self.mobile_disloc_view.set_folder(str(folder))
        self.select_stage(3)
        self.show_banner(f"Loaded Stage 3 output folder into Stage 4: {folder}", kind="info")

    # Inline status banner
    def show_banner(self, message: str, *, kind: str = "info") -> None:
        obj_name = {"error": "BannerError", "success": "BannerSuccess"}.get(kind, "BannerInfo")
        self._banner.setObjectName(obj_name)
        self._banner.style().unpolish(self._banner)
        self._banner.style().polish(self._banner)
        self._banner_label.setText(message)
        self._banner.setVisible(True)

    def hide_banner(self) -> None:
        self._banner.setVisible(False)

    def banner_is_visible(self) -> bool:
        return not self._banner.isHidden()

    def banner_text(self) -> str:
        return self._banner_label.text()

    # Worker execution
    def _set_busy(self, busy: bool) -> None:
        self.polycrystal_view.set_busy(busy)
        self.intersections_view.set_busy(busy)
        self.grain_view.set_busy(busy)
        self.mobile_disloc_view.set_busy(busy)
        self._progress.setVisible(busy)
        self._cancel_btn.setEnabled(busy)

    def _start_worker(self, worker: BaseStageWorker) -> None:
        if self._active_worker is not None:
            self.show_banner("A stage is already running. Wait or cancel it first.", kind="error")
            return
        self.hide_banner()
        self._active_worker = worker
        self._set_busy(True)
        worker.signals.log_line.connect(self._append_log)
        worker.signals.finished.connect(self._on_worker_finished)
        worker.signals.failed.connect(self._on_worker_failed)
        self._pool.start(worker)

    def _cancel_active(self) -> None:
        if self._active_worker is not None:
            self._append_log("[Pipeline] Cancellation requested...")
            self._active_worker.cancel()

    def _append_log(self, line: str) -> None:
        self._log.appendPlainText(line)

    def _on_worker_finished(self, stage_name: str, output_path: str) -> None:
        self._active_worker = None
        self._set_busy(False)
        out = Path(output_path)
        if stage_name == "polycrystal":
            self.polycrystal_view.set_last_output(out)
        elif stage_name == "intersections":
            self.intersections_view.set_last_output(out)
        elif stage_name == "grain_analysis":
            self.grain_view.set_last_output(out)
        self.show_banner(f"{stage_name} finished -> {output_path}", kind="success")

    def _on_worker_failed(self, stage_name: str, error_msg: str) -> None:
        self._active_worker = None
        self._set_busy(False)
        self._append_log(f"[ERROR] {stage_name}: {error_msg}")
        self.show_banner(error_msg, kind="error")

    # Stage triggers
    def trigger_polycrystal_run(self) -> None:
        try:
            cfg = build_polycrystal_config(self.polycrystal_view.build_job())
        except ValidationError as exc:
            self.show_banner(str(exc), kind="error")
            return
        self._start_worker(PolycrystalWorker(cfg))

    def trigger_intersections_run(self) -> None:
        try:
            job = self.intersections_view.build_job()
            argv = build_intersections_argv(job)
        except ValidationError as exc:
            self.show_banner(str(exc), kind="error")
            return
        self._start_worker(IntersectionsWorker(argv, job.output_dir, PROJECT_ROOT))

    def trigger_grain_analysis_run(self) -> None:
        try:
            configs = build_grain_analysis_configs(self.grain_view.build_job())
        except ValidationError as exc:
            self.show_banner(str(exc), kind="error")
            return
        self._start_worker(GrainAnalysisWorker(configs))

    def trigger_mobile_dislocations_run(self) -> None:
        try:
            job = self.mobile_disloc_view.build_job()
            config = build_mobile_dislocation_config(job)
        except ValidationError as exc:
            self.show_banner(str(exc), kind="error")
            return
        self._start_worker(MobileDislocationWorker(job, config))
