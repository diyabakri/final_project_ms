"""Cluster tab UI: simplified Connection, progressive-disclosure Submit Job, and split Jobs & Outputs."""

from __future__ import annotations

import posixpath
from pathlib import Path

from PyQt6.QtCore import Qt, QThreadPool, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QTextCursor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from gui.cluster.models import (
    DEFAULT_PROFILE_PATH,
    ClusterConnectionConfig,
    SbatchJobSpec,
    SlurmJobRecord,
    SubmittedJob,
    load_cluster_profile,
    render_sbatch_script,
    save_cluster_profile,
    validate_connection_config,
)
from gui.cluster.sftp_service import SftpService
from gui.cluster.slurm_service import SlurmService
from gui.cluster.ssh_client import ParamikoSSHClient
from gui.cluster.workers import ClusterWorker
from gui.models import ValidationError
from gui.ui.sftp_browser import RemotePathDialog, SftpBrowserWidget
from gui.ui.stage_views import _PathRow, _make_card, _make_label, _wrap_scroll

_STATE_COLORS: dict[str, str] = {
    "RUNNING": "#34D399",
    "COMPLETING": "#34D399",
    "COMPLETED": "#60A5FA",
    "PENDING": "#FBBF24",
    "CONFIGURING": "#FBBF24",
    "FAILED": "#F87171",
    "TIMEOUT": "#F87171",
    "CANCELLED": "#F87171",
    "OUT_OF_MEMORY": "#F87171",
}


class ClusterView(QWidget):
    """Slurm cluster view split into Connection, Submit Job, and Jobs & Outputs."""

    status_message = pyqtSignal(str, str)  # (message, kind: info|success|error)
    log_message = pyqtSignal(str)

    def __init__(
        self,
        service: SlurmService | None = None,
        profile_path: Path = DEFAULT_PROFILE_PATH,
    ) -> None:
        super().__init__()
        self._service = service or SlurmService(ParamikoSSHClient())
        self._sftp = SftpService(self._service.ssh)
        self._profile_path = profile_path
        self._pool = QThreadPool.globalInstance()
        self._in_flight: set[str] = set()
        self._jobs: list[SlurmJobRecord] = []

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(10_000)
        self._poll_timer.timeout.connect(self._on_poll_tick)

        self._build_ui()
        self._load_saved_profile()
        self.regenerate_sbatch_preview()
        self._sync_auth_fields()
        self._sync_connection_state(False)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 14, 20, 10)
        outer.setSpacing(10)

        header_row = QHBoxLayout()
        title = QLabel("Cluster")
        title.setObjectName("PageTitle")
        subtitle = QLabel("Slurm SSH · LAMMPS jobs & live outputs")
        subtitle.setObjectName("CaptionText")

        self.conn_badge = QLabel("Disconnected")
        self.conn_badge.setObjectName("StatusBadgeOff")
        self.conn_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)

        header_row.addWidget(title)
        header_row.addSpacing(10)
        header_row.addWidget(subtitle, 1, Qt.AlignmentFlag.AlignVCenter)
        header_row.addWidget(self.conn_badge, 0, Qt.AlignmentFlag.AlignVCenter)
        outer.addLayout(header_row)

        self.subtabs = QTabWidget()
        self.subtabs.setObjectName("ClusterTabs")
        self.subtabs.addTab(self._build_connection_tab(), "Connection")
        self.subtabs.addTab(self._build_sbatch_tab(), "Submit Job")
        self.subtabs.addTab(self._build_monitor_tab(), "Jobs & Outputs")
        self.sftp_browser = SftpBrowserWidget(
            self._sftp,
            default_local_dir_fn=lambda: Path(self.local_out_dir.text() or "output/cluster"),
        )
        self.sftp_browser.status_message.connect(self.status_message.emit)
        self.sftp_browser.log_message.connect(self.log_message.emit)
        self.sftp_browser.remote_dir_chosen.connect(self.remote_out_edit.setText)
        self.subtabs.addTab(self.sftp_browser, "SFTP Files")
        outer.addWidget(self.subtabs, 1)

    # ------------------------------------------------------------------
    # Sub-tab 1: Connection (only active auth fields shown)
    # ------------------------------------------------------------------
    def _build_connection_tab(self) -> QWidget:
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(14)

        ssh_card, ssh_layout = _make_card("SSH Login")
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(10)

        self.host_edit = QLineEdit()
        self.host_edit.setPlaceholderText("IP or hostname (e.g. 192.168.1.50)")
        self.port_spin = QSpinBox()
        self.port_spin.setRange(1, 65535)
        self.port_spin.setValue(22)
        self.user_edit = QLineEdit()
        self.user_edit.setPlaceholderText("Username")

        self.password_radio = QRadioButton("Password")
        self.keypair_radio = QRadioButton("SSH Keypair")
        self.password_radio.setChecked(True)
        auth_group = QButtonGroup(self)
        auth_group.addButton(self.password_radio)
        auth_group.addButton(self.keypair_radio)
        self.password_radio.toggled.connect(self._sync_auth_fields)

        auth_row = QHBoxLayout()
        auth_row.setSpacing(16)
        auth_row.addWidget(self.password_radio)
        auth_row.addWidget(self.keypair_radio)
        auth_row.addStretch(1)

        self._password_label = _make_label("Password")
        self.password_edit = QLineEdit()
        self.password_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.password_edit.setPlaceholderText("SSH password (never saved to disk)")

        self._key_label = _make_label("Private Key")
        self.key_path = _PathRow("Private key path (e.g. ~/.ssh/id_ed25519)", directory=False)

        self._passphrase_label = _make_label("Passphrase")
        self.key_passphrase_edit = QLineEdit()
        self.key_passphrase_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_passphrase_edit.setPlaceholderText("Optional key passphrase (never saved)")

        grid.addWidget(_make_label("Host / IP"), 0, 0)
        grid.addWidget(self.host_edit, 0, 1)
        grid.addWidget(_make_label("Port"), 0, 2)
        grid.addWidget(self.port_spin, 0, 3)

        grid.addWidget(_make_label("Username"), 1, 0)
        grid.addWidget(self.user_edit, 1, 1)
        grid.addWidget(_make_label("Auth"), 1, 2)
        grid.addLayout(auth_row, 1, 3)

        grid.addWidget(self._password_label, 2, 0)
        grid.addWidget(self.password_edit, 2, 1, 1, 3)
        grid.addWidget(self._key_label, 3, 0)
        grid.addWidget(self.key_path, 3, 1, 1, 3)
        grid.addWidget(self._passphrase_label, 4, 0)
        grid.addWidget(self.key_passphrase_edit, 4, 1, 1, 3)

        grid.setColumnStretch(1, 2)
        grid.setColumnStretch(3, 1)
        ssh_layout.addLayout(grid)
        layout.addWidget(ssh_card)

        paths_card, paths_layout = _make_card("LAMMPS & Output Paths")
        pgrid = QGridLayout()
        pgrid.setHorizontalSpacing(14)
        pgrid.setVerticalSpacing(10)

        self.lammps_exec_edit = QLineEdit("/home/bakridi/cuda_dev/build_gpu_2/lmp")
        self.lammps_exec_edit.setObjectName("PathInput")
        self.lammps_exec_edit.editingFinished.connect(self.regenerate_sbatch_preview)
        self.browse_lammps_btn = QPushButton("Browse…")
        self.browse_lammps_btn.setObjectName("SecondaryButton")
        self.browse_lammps_btn.clicked.connect(self._browse_remote_lammps)

        lmp_row = QHBoxLayout()
        lmp_row.setSpacing(6)
        lmp_row.addWidget(self.lammps_exec_edit, 1)
        lmp_row.addWidget(self.browse_lammps_btn)

        self.remote_out_edit = QLineEdit("/home/bakridi/cuda_dev")
        self.remote_out_edit.setObjectName("PathInput")
        self.browse_remote_out_btn = QPushButton("Browse…")
        self.browse_remote_out_btn.setObjectName("SecondaryButton")
        self.browse_remote_out_btn.clicked.connect(self._browse_remote_output_dir)

        remote_out_row = QHBoxLayout()
        remote_out_row.setSpacing(6)
        remote_out_row.addWidget(self.remote_out_edit, 1)
        remote_out_row.addWidget(self.browse_remote_out_btn)

        self.local_out_dir = _PathRow(
            "Local directory for downloaded job outputs",
            directory=True,
            default="output/cluster",
        )

        pgrid.addWidget(_make_label("LAMMPS Executable"), 0, 0)
        pgrid.addLayout(lmp_row, 0, 1)
        pgrid.addWidget(_make_label("Remote Output Dir"), 1, 0)
        pgrid.addLayout(remote_out_row, 1, 1)
        pgrid.addWidget(_make_label("Local Download Dir"), 2, 0)
        pgrid.addWidget(self.local_out_dir, 2, 1)
        pgrid.setColumnStretch(1, 1)
        paths_layout.addLayout(pgrid)
        layout.addWidget(paths_card)

        actions = QHBoxLayout()
        actions.setSpacing(10)
        self.connect_btn = QPushButton("Connect && Verify")
        self.connect_btn.setObjectName("PrimaryButton")
        self.connect_btn.clicked.connect(self.connect_cluster)

        self.disconnect_btn = QPushButton("Disconnect")
        self.disconnect_btn.setObjectName("SecondaryButton")
        self.disconnect_btn.clicked.connect(self.disconnect_cluster)

        self.save_profile_btn = QPushButton("Save Profile")
        self.save_profile_btn.setObjectName("GhostButton")
        self.save_profile_btn.clicked.connect(self.save_profile)

        actions.addWidget(self.connect_btn)
        actions.addWidget(self.disconnect_btn)
        actions.addWidget(self.save_profile_btn)
        actions.addStretch(1)
        layout.addLayout(actions)
        layout.addStretch(1)
        return _wrap_scroll(body)

    # ------------------------------------------------------------------
    # Sub-tab 2: Submit Job (essentials visible, advanced collapsed)
    # ------------------------------------------------------------------
    def _build_sbatch_tab(self) -> QWidget:
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(14)

        # Essential parameters only (Miller's Law: <= 7 items)
        ess_card, ess_layout = _make_card("Job Essentials")
        egrid = QGridLayout()
        egrid.setHorizontalSpacing(14)
        egrid.setVerticalSpacing(10)

        self.job_name_edit = QLineEdit("grain_relax")
        self.walltime_edit = QLineEdit("04:00:00")

        self.nodes_spin = QSpinBox()
        self.nodes_spin.setRange(1, 1024)
        self.nodes_spin.setValue(1)

        self.ntasks_spin = QSpinBox()
        self.ntasks_spin.setRange(1, 512)
        self.ntasks_spin.setValue(4)

        self.gpus_spin = QSpinBox()
        self.gpus_spin.setRange(0, 64)
        self.gpus_spin.setValue(4)

        self.lammps_input_file = _PathRow(
            "Optional local LAMMPS input script to upload",
            directory=False,
        )
        self.lammps_input_file.line_edit.textChanged.connect(self._on_input_file_changed)

        self.remote_input_name = QLineEdit("/home/bakridi/cuda_dev/in.re")
        self.remote_input_name.setObjectName("PathInput")

        egrid.addWidget(_make_label("Job Name"), 0, 0)
        egrid.addWidget(self.job_name_edit, 0, 1)
        egrid.addWidget(_make_label("Walltime"), 0, 2)
        egrid.addWidget(self.walltime_edit, 0, 3)

        egrid.addWidget(_make_label("Nodes"), 1, 0)
        egrid.addWidget(self.nodes_spin, 1, 1)
        egrid.addWidget(_make_label("Tasks / Node"), 1, 2)
        egrid.addWidget(self.ntasks_spin, 1, 3)

        egrid.addWidget(_make_label("GPUs / Node"), 2, 0)
        egrid.addWidget(self.gpus_spin, 2, 1)
        egrid.addWidget(_make_label("IN_FILE Path"), 2, 2)
        egrid.addWidget(self.remote_input_name, 2, 3)

        egrid.addWidget(_make_label("Upload Input File"), 3, 0)
        egrid.addWidget(self.lammps_input_file, 3, 1, 1, 3)

        egrid.setColumnStretch(1, 1)
        egrid.setColumnStretch(3, 1)
        ess_layout.addLayout(egrid)
        layout.addWidget(ess_card)

        # Progressive disclosure toggle for advanced Slurm / MPI / extra uploads
        self.advanced_toggle_btn = QPushButton("Show Advanced Slurm, MPI & Upload Options ▸")
        self.advanced_toggle_btn.setObjectName("ToggleButton")
        self.advanced_toggle_btn.setCheckable(True)
        self.advanced_toggle_btn.toggled.connect(self._toggle_advanced_section)
        layout.addWidget(self.advanced_toggle_btn)

        self.advanced_panel = QFrame()
        self.advanced_panel.setObjectName("Card")
        adv_layout = QVBoxLayout(self.advanced_panel)
        adv_layout.setContentsMargins(16, 14, 16, 14)
        adv_layout.setSpacing(12)

        agrid = QGridLayout()
        agrid.setHorizontalSpacing(14)
        agrid.setVerticalSpacing(10)

        self.partition_edit = QLineEdit()
        self.partition_edit.setPlaceholderText("Optional (e.g. gpu)")
        self.account_edit = QLineEdit()
        self.account_edit.setPlaceholderText("Optional account")
        self.cpus_spin = QSpinBox()
        self.cpus_spin.setRange(1, 256)
        self.cpus_spin.setValue(1)
        self.memory_edit = QLineEdit()
        self.memory_edit.setPlaceholderText("Optional (e.g. 64G)")
        self.gres_edit = QLineEdit("gpu:4")

        self.launcher_combo = QComboBox()
        self.launcher_combo.addItem("mpirun -np $SLURM_NTASKS", "mpirun")
        self.launcher_combo.addItem("srun (Slurm native)", "srun")
        self.launcher_combo.addItem("Direct executable", "direct")

        self.launcher_args_edit = QLineEdit(
            "--mca mtl ^ofi --mca btl self,vader,tcp --display-allocation "
            "--map-by core:OVERSUBSCRIBE --bind-to core:overload-allowed"
        )
        self.launcher_args_edit.setObjectName("PathInput")

        self.extra_args_edit = QLineEdit("-sf gpu -pk gpu 4")
        self.extra_args_edit.setObjectName("PathInput")

        self.stdout_edit = QLineEdit("relax.%j.out")
        self.stdout_edit.setObjectName("PathInput")
        self.stderr_edit = QLineEdit("")
        self.stderr_edit.setObjectName("PathInput")
        self.stderr_edit.setPlaceholderText("Empty = merge into stdout")

        self.pre_commands_edit = QPlainTextEdit()
        self.pre_commands_edit.setObjectName("CodeEditor")
        self.pre_commands_edit.setPlainText("module load anaconda\nsource activate cuda")
        self.pre_commands_edit.setFixedHeight(64)

        agrid.addWidget(_make_label("Partition"), 0, 0)
        agrid.addWidget(self.partition_edit, 0, 1)
        agrid.addWidget(_make_label("Account"), 0, 2)
        agrid.addWidget(self.account_edit, 0, 3)

        agrid.addWidget(_make_label("CPUs / Task"), 1, 0)
        agrid.addWidget(self.cpus_spin, 1, 1)
        agrid.addWidget(_make_label("Memory"), 1, 2)
        agrid.addWidget(self.memory_edit, 1, 3)

        agrid.addWidget(_make_label("GRES"), 2, 0)
        agrid.addWidget(self.gres_edit, 2, 1)
        agrid.addWidget(_make_label("MPI Launcher"), 2, 2)
        agrid.addWidget(self.launcher_combo, 2, 3)

        agrid.addWidget(_make_label("MPI Args"), 3, 0)
        agrid.addWidget(self.launcher_args_edit, 3, 1, 1, 3)

        agrid.addWidget(_make_label("LAMMPS Args"), 4, 0)
        agrid.addWidget(self.extra_args_edit, 4, 1, 1, 3)

        agrid.addWidget(_make_label("Stdout File"), 5, 0)
        agrid.addWidget(self.stdout_edit, 5, 1)
        agrid.addWidget(_make_label("Stderr File"), 5, 2)
        agrid.addWidget(self.stderr_edit, 5, 3)

        agrid.addWidget(_make_label("Pre-run"), 6, 0, Qt.AlignmentFlag.AlignTop)
        agrid.addWidget(self.pre_commands_edit, 6, 1, 1, 3)
        agrid.setColumnStretch(1, 1)
        agrid.setColumnStretch(3, 1)
        adv_layout.addLayout(agrid)

        adv_layout.addWidget(_make_label("Extra Files to Upload (data / potentials / restarts)"))
        self.upload_list = QListWidget()
        self.upload_list.setMaximumHeight(90)
        adv_layout.addWidget(self.upload_list)

        fbtn_row = QHBoxLayout()
        add_files_btn = QPushButton("Add Files…")
        add_files_btn.setObjectName("SecondaryButton")
        add_files_btn.clicked.connect(self._add_upload_files)
        rm_file_btn = QPushButton("Remove")
        rm_file_btn.setObjectName("GhostButton")
        rm_file_btn.clicked.connect(self._remove_upload_files)
        clear_files_btn = QPushButton("Clear")
        clear_files_btn.setObjectName("GhostButton")
        clear_files_btn.clicked.connect(self.upload_list.clear)
        fbtn_row.addWidget(add_files_btn)
        fbtn_row.addWidget(rm_file_btn)
        fbtn_row.addWidget(clear_files_btn)
        fbtn_row.addStretch(1)
        adv_layout.addLayout(fbtn_row)

        self.advanced_panel.setVisible(False)
        layout.addWidget(self.advanced_panel)

        # SBatch script preview + submit CTA
        preview_card, preview_layout = _make_card("SBatch Script")
        self.sbatch_editor = QPlainTextEdit()
        self.sbatch_editor.setObjectName("CodeEditor")
        self.sbatch_editor.setMinimumHeight(170)
        preview_layout.addWidget(self.sbatch_editor)

        sbtn_row = QHBoxLayout()
        sbtn_row.setSpacing(10)
        self.regen_btn = QPushButton("Regenerate")
        self.regen_btn.setObjectName("SecondaryButton")
        self.regen_btn.clicked.connect(self.regenerate_sbatch_preview)

        self.save_sbatch_btn = QPushButton("Save .sbatch…")
        self.save_sbatch_btn.setObjectName("SecondaryButton")
        self.save_sbatch_btn.clicked.connect(self.save_sbatch_locally)

        self.submit_btn = QPushButton("Upload && Submit (sbatch)")
        self.submit_btn.setObjectName("PrimaryButton")
        self.submit_btn.clicked.connect(self.submit_sbatch_job)

        sbtn_row.addWidget(self.regen_btn)
        sbtn_row.addWidget(self.save_sbatch_btn)
        sbtn_row.addStretch(1)
        sbtn_row.addWidget(self.submit_btn)
        preview_layout.addLayout(sbtn_row)
        layout.addWidget(preview_card)
        layout.addStretch(1)
        return _wrap_scroll(body)

    # ------------------------------------------------------------------
    # Sub-tab 3: Jobs & Outputs (resizable splitter, 1-click outputs)
    # ------------------------------------------------------------------
    def _build_monitor_tab(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)

        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setObjectName("PrimaryButton")
        self.refresh_btn.clicked.connect(self.refresh_jobs)

        self.history_cb = QCheckBox("History (sacct)")
        self.auto_refresh_cb = QCheckBox("Auto (10s)")
        self.auto_refresh_cb.toggled.connect(self._toggle_auto_refresh)

        self.download_btn = QPushButton("Download Outputs")
        self.download_btn.setObjectName("SecondaryButton")
        self.download_btn.clicked.connect(self.download_selected_outputs)

        self.cancel_job_btn = QPushButton("Cancel Job")
        self.cancel_job_btn.setObjectName("DestructiveButton")
        self.cancel_job_btn.clicked.connect(self.cancel_selected_job)

        toolbar.addWidget(self.refresh_btn)
        toolbar.addWidget(self.history_cb)
        toolbar.addWidget(self.auto_refresh_cb)
        toolbar.addStretch(1)
        toolbar.addWidget(self.download_btn)
        toolbar.addWidget(self.cancel_job_btn)
        layout.addLayout(toolbar)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setHandleWidth(6)

        # Top pane: clean 5-column jobs table
        self.jobs_table = QTableWidget(0, 5)
        self.jobs_table.setHorizontalHeaderLabels(["Job ID", "Name", "State", "Elapsed / Limit", "Nodes"])
        self.jobs_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.jobs_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.jobs_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.jobs_table.verticalHeader().setVisible(False)
        self.jobs_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.jobs_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.jobs_table.itemSelectionChanged.connect(self._on_job_selected)
        self.jobs_table.setMinimumHeight(110)
        splitter.addWidget(self.jobs_table)

        # Bottom pane: generous, prominent Job Output Viewer
        out_card = QFrame()
        out_card.setObjectName("Card")
        out_layout = QVBoxLayout(out_card)
        out_layout.setContentsMargins(14, 12, 14, 12)
        out_layout.setSpacing(8)

        out_header = QHBoxLayout()
        out_header.setSpacing(8)
        self.selected_job_label = QLabel("Job Output — select a job above")
        self.selected_job_label.setObjectName("SectionHeader")

        self.btn_view_stdout = QPushButton("Stdout")
        self.btn_view_stdout.setObjectName("SecondaryButton")
        self.btn_view_stdout.clicked.connect(self._fetch_job_stdout)

        self.btn_view_lammps_log = QPushButton("log.lammps")
        self.btn_view_lammps_log.setObjectName("SecondaryButton")
        self.btn_view_lammps_log.clicked.connect(lambda: self._fetch_named_log("log.lammps"))

        self.inspect_btn = QPushButton("Details (scontrol)")
        self.inspect_btn.setObjectName("GhostButton")
        self.inspect_btn.clicked.connect(self.inspect_selected_job)

        out_header.addWidget(self.selected_job_label, 1)
        out_header.addWidget(self.btn_view_stdout)
        out_header.addWidget(self.btn_view_lammps_log)
        out_header.addWidget(self.inspect_btn)
        out_layout.addLayout(out_header)

        file_bar = QHBoxLayout()
        file_bar.setSpacing(8)
        self.log_file_combo = QComboBox()
        self.log_file_combo.setEditable(True)
        self.log_file_combo.addItems(["relax.%j.out", "log.lammps", "slurm-%j.out"])

        self.tail_btn = QPushButton("Fetch Tail (2000)")
        self.tail_btn.setObjectName("SecondaryButton")
        self.tail_btn.clicked.connect(self.fetch_selected_log)

        self.download_file_btn = QPushButton("Download File…")
        self.download_file_btn.setObjectName("SecondaryButton")
        self.download_file_btn.clicked.connect(self.download_selected_log_file)

        file_bar.addWidget(_make_label("File"))
        file_bar.addWidget(self.log_file_combo, 1)
        file_bar.addWidget(self.tail_btn)
        file_bar.addWidget(self.download_file_btn)
        out_layout.addLayout(file_bar)

        self.remote_log_view = QPlainTextEdit()
        self.remote_log_view.setObjectName("LogOutput")
        self.remote_log_view.setReadOnly(True)
        self.remote_log_view.setPlaceholderText("Select a job to inspect its stdout, log.lammps, or scontrol details.")
        self.remote_log_view.setMinimumHeight(180)
        out_layout.addWidget(self.remote_log_view, 1)

        splitter.addWidget(out_card)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        layout.addWidget(splitter, 1)
        return panel

    # ------------------------------------------------------------------
    # State helpers & config builders
    # ------------------------------------------------------------------
    def _sync_auth_fields(self) -> None:
        use_password = self.password_radio.isChecked()
        self._password_label.setVisible(use_password)
        self.password_edit.setVisible(use_password)
        self.password_edit.setEnabled(use_password)

        self._key_label.setVisible(not use_password)
        self.key_path.setVisible(not use_password)
        self.key_path.setEnabled(not use_password)

        self._passphrase_label.setVisible(not use_password)
        self.key_passphrase_edit.setVisible(not use_password)
        self.key_passphrase_edit.setEnabled(not use_password)

    def _toggle_advanced_section(self, expanded: bool) -> None:
        self.advanced_panel.setVisible(expanded)
        self.advanced_toggle_btn.setText(
            "Hide Advanced Slurm, MPI & Upload Options ▾"
            if expanded
            else "Show Advanced Slurm, MPI & Upload Options ▸"
        )

    def _sync_connection_state(self, connected: bool, label: str = "") -> None:
        for widget in (
            self.disconnect_btn,
            self.submit_btn,
            self.refresh_btn,
            self.inspect_btn,
            self.download_btn,
            self.cancel_job_btn,
            self.tail_btn,
            self.download_file_btn,
            self.btn_view_stdout,
            self.btn_view_lammps_log,
            self.browse_remote_out_btn,
            self.browse_lammps_btn,
        ):
            widget.setEnabled(connected)
        self.sftp_browser.set_connected(connected)
        self.conn_badge.setObjectName("StatusBadgeOn" if connected else "StatusBadgeOff")
        self.conn_badge.setText(label if connected else "Disconnected")
        self.conn_badge.style().unpolish(self.conn_badge)
        self.conn_badge.style().polish(self.conn_badge)

    def build_connection_config(self) -> ClusterConnectionConfig:
        key_text = self.key_path.text()
        return ClusterConnectionConfig(
            host=self.host_edit.text().strip(),
            port=self.port_spin.value(),
            username=self.user_edit.text().strip(),
            auth_mode="password" if self.password_radio.isChecked() else "keypair",
            password=self.password_edit.text(),
            key_path=Path(key_text) if key_text else Path(""),
            key_passphrase=self.key_passphrase_edit.text(),
            lammps_executable=self.lammps_exec_edit.text().strip(),
            remote_output_dir=self.remote_out_edit.text().strip(),
            local_output_dir=Path(self.local_out_dir.text() or "output/cluster"),
        )

    def build_sbatch_spec(self) -> SbatchJobSpec:
        return SbatchJobSpec(
            job_name=self.job_name_edit.text().strip(),
            partition=self.partition_edit.text().strip(),
            account=self.account_edit.text().strip(),
            nodes=self.nodes_spin.value(),
            ntasks_per_node=self.ntasks_spin.value(),
            cpus_per_task=self.cpus_spin.value(),
            gres=self.gres_edit.text().strip(),
            gpus_per_node=self.gpus_spin.value(),
            walltime=self.walltime_edit.text().strip(),
            memory=self.memory_edit.text().strip(),
            launcher=str(self.launcher_combo.currentData()),
            launcher_args=self.launcher_args_edit.text().strip(),
            lammps_executable=self.lammps_exec_edit.text().strip(),
            input_filename=self.remote_input_name.text().strip(),
            stdout_pattern=self.stdout_edit.text().strip(),
            stderr_pattern=self.stderr_edit.text().strip(),
            pre_commands=self.pre_commands_edit.toPlainText(),
            extra_lammps_args=self.extra_args_edit.text().strip(),
        )

    def _load_saved_profile(self) -> None:
        try:
            cfg = load_cluster_profile(self._profile_path)
        except Exception:
            return
        if cfg.host:
            self.host_edit.setText(cfg.host)
        self.port_spin.setValue(cfg.port)
        if cfg.username:
            self.user_edit.setText(cfg.username)
        if cfg.auth_mode == "keypair":
            self.keypair_radio.setChecked(True)
        if str(cfg.key_path) not in ("", "."):
            self.key_path.set_text(str(cfg.key_path))
        if cfg.lammps_executable:
            self.lammps_exec_edit.setText(cfg.lammps_executable)
        if cfg.remote_output_dir:
            self.remote_out_edit.setText(cfg.remote_output_dir)
        self.local_out_dir.set_text(str(cfg.local_output_dir))

    def _persist_profile_if_configured(self) -> None:
        cfg = self.build_connection_config()
        if cfg.host or cfg.username:
            save_cluster_profile(cfg, self._profile_path)

    def save_profile(self) -> None:
        save_cluster_profile(self.build_connection_config(), self._profile_path)
        self.status_message.emit(f"Saved connection profile to {self._profile_path}", "info")

    def _browse_remote_output_dir(self) -> None:
        if not self._sftp.is_connected():
            self.status_message.emit("Connect to SSH cluster first to browse remote folders.", "error")
            return
        start_dir = self.remote_out_edit.text().strip() or "~"
        dlg = RemotePathDialog(
            self._sftp,
            initial_dir=start_dir,
            mode="dir",
            title="Choose Remote Output Directory",
            parent=self,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.selected_path:
            self.remote_out_edit.setText(dlg.selected_path)

    def _browse_remote_lammps(self) -> None:
        if not self._sftp.is_connected():
            self.status_message.emit("Connect to SSH cluster first to browse remote files.", "error")
            return
        current = self.lammps_exec_edit.text().strip()
        start_dir = posixpath.dirname(current) if current else "~"
        dlg = RemotePathDialog(
            self._sftp,
            initial_dir=start_dir or "~",
            mode="file",
            title="Choose Remote LAMMPS Executable",
            parent=self,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.selected_path:
            self.lammps_exec_edit.setText(dlg.selected_path)
            self.regenerate_sbatch_preview()

    # ------------------------------------------------------------------
    # Async worker dispatch
    # ------------------------------------------------------------------
    def _run_async(self, op_name: str, fn) -> None:
        if op_name in self._in_flight:
            return
        self._in_flight.add(op_name)
        worker = ClusterWorker(op_name, fn)
        worker.signals.succeeded.connect(self._on_worker_succeeded)
        worker.signals.failed.connect(self._on_worker_failed)
        self._pool.start(worker)

    def _on_worker_succeeded(self, op_name: str, payload: object) -> None:
        self._in_flight.discard(op_name)
        if op_name == "connect":
            cfg = self.build_connection_config()
            self._sync_connection_state(True, f"{cfg.username}@{cfg.host}")
            self.connect_btn.setEnabled(True)
            self.log_message.emit(f"[Cluster] Connected -> {payload}")
            self.status_message.emit(f"Connected to {cfg.host}. {payload}", "success")
            self.refresh_jobs()
            self.sftp_browser.navigate_to(cfg.remote_output_dir or "~")
        elif op_name == "submit" and isinstance(payload, SubmittedJob):
            self.submit_btn.setEnabled(True)
            msg = f"Submitted Slurm job {payload.job_id} in {payload.remote_dir}"
            self.log_message.emit(f"[Cluster] {msg}")
            self.status_message.emit(msg, "success")
            self.subtabs.setCurrentIndex(2)
            self.refresh_jobs()
        elif op_name == "refresh" and isinstance(payload, list):
            self._populate_jobs(payload)
        elif op_name == "cancel":
            self.log_message.emit(f"[Cluster] {payload}")
            self.status_message.emit(str(payload), "info")
            self.refresh_jobs()
        elif op_name == "inspect":
            self.remote_log_view.setPlainText(str(payload))
        elif op_name == "tail":
            self.remote_log_view.setPlainText(str(payload))
            self.remote_log_view.moveCursor(QTextCursor.MoveOperation.End)
            bar = self.remote_log_view.verticalScrollBar()
            bar.setValue(bar.maximum())
        elif op_name == "download" and isinstance(payload, list):
            msg = f"Downloaded {len(payload)} file(s) to {self.local_out_dir.text()}"
            self.log_message.emit(f"[Cluster] {msg}")
            self.status_message.emit(msg, "success")
        elif op_name == "download_file" and isinstance(payload, Path):
            msg = f"Downloaded output file -> {payload}"
            self.log_message.emit(f"[Cluster] {msg}")
            self.status_message.emit(msg, "success")

    def _on_worker_failed(self, op_name: str, error_msg: str) -> None:
        self._in_flight.discard(op_name)
        if op_name == "connect":
            self.connect_btn.setEnabled(True)
            self._sync_connection_state(False)
        elif op_name == "submit":
            self.submit_btn.setEnabled(self._service.is_connected())
        self.log_message.emit(f"[Cluster ERROR] {op_name}: {error_msg}")
        self.status_message.emit(error_msg, "error")

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def connect_cluster(self) -> None:
        cfg = self.build_connection_config()
        try:
            validate_connection_config(cfg)
        except ValidationError as exc:
            self.status_message.emit(str(exc), "error")
            return
        self.connect_btn.setEnabled(False)
        self._persist_profile_if_configured()
        self.log_message.emit(f"[Cluster] Connecting to {cfg.username}@{cfg.host}:{cfg.port}…")

        def _do_connect() -> str:
            self._service.connect(cfg)
            return self._service.test_environment(cfg)

        self._run_async("connect", _do_connect)

    def disconnect_cluster(self) -> None:
        self._poll_timer.stop()
        self.auto_refresh_cb.setChecked(False)
        self._service.disconnect()
        self._sync_connection_state(False)
        self.status_message.emit("Disconnected from cluster.", "info")

    def _on_input_file_changed(self, text: str) -> None:
        cleaned = text.strip()
        if cleaned:
            self.remote_input_name.setText(Path(cleaned).name)
            self.regenerate_sbatch_preview()

    def _add_upload_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Select Files to Upload with Job")
        existing = {self.upload_list.item(i).text() for i in range(self.upload_list.count())}
        for path in files:
            if path and path not in existing:
                self.upload_list.addItem(path)

    def _remove_upload_files(self) -> None:
        for item in self.upload_list.selectedItems():
            self.upload_list.takeItem(self.upload_list.row(item))

    def regenerate_sbatch_preview(self) -> None:
        try:
            script = render_sbatch_script(self.build_sbatch_spec())
        except ValidationError as exc:
            self.status_message.emit(str(exc), "error")
            return
        self.sbatch_editor.setPlainText(script)

    def save_sbatch_locally(self) -> None:
        default_name = f"{self.job_name_edit.text().strip() or 'grain_relax'}.sbatch"
        path, _ = QFileDialog.getSaveFileName(self, "Save SBatch Script", default_name, "SBatch (*.sbatch *.sh);;All (*)")
        if not path:
            return
        Path(path).write_text(self.sbatch_editor.toPlainText().replace("\r\n", "\n"), encoding="utf-8")
        self.status_message.emit(f"Saved SBatch script to {path}", "success")

    def submit_sbatch_job(self) -> None:
        cfg = self.build_connection_config()
        spec = self.build_sbatch_spec()
        script_text = self.sbatch_editor.toPlainText().strip()
        if not script_text:
            self.status_message.emit("SBatch script is empty.", "error")
            return
        try:
            render_sbatch_script(spec)
        except ValidationError as exc:
            self.status_message.emit(str(exc), "error")
            return

        local_files: list[Path] = []
        primary_input = self.lammps_input_file.text()
        if primary_input:
            local_files.append(Path(primary_input))
        for i in range(self.upload_list.count()):
            p = Path(self.upload_list.item(i).text())
            if p not in local_files:
                local_files.append(p)

        self.submit_btn.setEnabled(False)
        self.log_message.emit(f"[Cluster] Uploading {len(local_files)} file(s) and submitting {spec.job_name}…")
        self._run_async(
            "submit",
            lambda: self._service.submit_job(
                config=cfg,
                spec=spec,
                script_text=script_text,
                local_files=local_files,
            ),
        )

    def _toggle_auto_refresh(self, enabled: bool) -> None:
        if enabled and self._service.is_connected():
            self._poll_timer.start()
        else:
            self._poll_timer.stop()

    def _on_poll_tick(self) -> None:
        if self._service.is_connected():
            self.refresh_jobs()

    def refresh_jobs(self) -> None:
        if not self._service.is_connected():
            return
        user = self.user_edit.text().strip()
        include_hist = self.history_cb.isChecked()
        self._run_async("refresh", lambda: self._service.list_jobs(user, include_history=include_hist))

    def _populate_jobs(self, jobs: list[SlurmJobRecord]) -> None:
        self._jobs = jobs
        self.jobs_table.setRowCount(len(jobs))
        for row, job in enumerate(jobs):
            time_col = f"{job.elapsed} / {job.time_limit}" if job.time_limit else job.elapsed
            values = [job.job_id, job.name, job.state, time_col, job.nodes]
            for col, val in enumerate(values):
                item = QTableWidgetItem(val)
                item.setToolTip(f"Partition: {job.partition or '-'} | Dir: {job.work_dir}")
                if col == 2:
                    color = _STATE_COLORS.get(job.state.split()[0].upper())
                    if color:
                        item.setForeground(QColor(color))
                self.jobs_table.setItem(row, col, item)

    def _selected_job(self) -> SlurmJobRecord | None:
        row = self.jobs_table.currentRow()
        if 0 <= row < len(self._jobs):
            return self._jobs[row]
        self.status_message.emit("Select a Slurm job row first.", "error")
        return None

    def _default_stdout_filename(self, job_id: str) -> str:
        pattern = self.stdout_edit.text().strip() or "slurm-%j.out"
        return pattern.replace("%j", job_id)

    def _on_job_selected(self) -> None:
        row = self.jobs_table.currentRow()
        if not (0 <= row < len(self._jobs)):
            return
        job = self._jobs[row]
        stdout_name = self._default_stdout_filename(job.job_id)
        self.selected_job_label.setText(f"Job {job.job_id} ({job.name}) — {job.work_dir}")
        self.log_file_combo.clear()
        candidates = [stdout_name, "log.lammps", f"slurm-{job.job_id}.out", f"slurm-{job.job_id}.err"]
        seen: set[str] = set()
        for name in candidates:
            if name and name not in seen:
                self.log_file_combo.addItem(name)
                seen.add(name)
        if self._service.is_connected():
            self._fetch_named_log(stdout_name)

    def _fetch_job_stdout(self) -> None:
        job = self._selected_job()
        if job is None:
            return
        name = self._default_stdout_filename(job.job_id)
        self.log_file_combo.setCurrentText(name)
        self._fetch_named_log(name)

    def _fetch_named_log(self, filename: str) -> None:
        job = self._selected_job()
        if job is None:
            return
        self.log_file_combo.setCurrentText(filename)
        self._run_async("tail", lambda: self._service.fetch_job_log(job.work_dir, filename, lines=2000))

    def download_selected_log_file(self) -> None:
        job = self._selected_job()
        if job is None:
            return
        filename = self.log_file_combo.currentText().strip()
        if not filename:
            self.status_message.emit("Specify a remote output filename.", "error")
            return
        default_dir = Path(self.local_out_dir.text() or "output/cluster")
        default_target = str(default_dir / Path(filename).name)
        chosen, _ = QFileDialog.getSaveFileName(self, "Download Output File", default_target)
        if not chosen:
            return
        target = Path(chosen)
        self._run_async(
            "download_file",
            lambda: self._service.download_job_file(job.work_dir, filename, target),
        )

    def cancel_selected_job(self) -> None:
        job = self._selected_job()
        if job is None:
            return
        self._run_async("cancel", lambda: self._service.cancel_job(job.job_id))

    def inspect_selected_job(self) -> None:
        job = self._selected_job()
        if job is None:
            return
        self._run_async("inspect", lambda: self._service.inspect_job(job.job_id))

    def fetch_selected_log(self) -> None:
        filename = self.log_file_combo.currentText().strip()
        if not filename:
            self.status_message.emit("Specify a remote log filename.", "error")
            return
        self._fetch_named_log(filename)

    def download_selected_outputs(self) -> None:
        job = self._selected_job()
        if job is None:
            return
        local_target = Path(self.local_out_dir.text() or "output/cluster") / f"{job.name}_{job.job_id}"
        self._run_async("download", lambda: self._service.download_job_outputs(job.work_dir, local_target))

    def shutdown(self) -> None:
        self._poll_timer.stop()
        self.sftp_browser.shutdown()
        self._persist_profile_if_configured()
        self._service.disconnect()
