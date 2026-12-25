"""Stage configuration forms for Polycrystal, Intersections, Grain Analysis, and Mobile Dislocations."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from gui.models import (
    GrainAnalysisJob,
    IntersectionsJob,
    MobileDislocationJob,
    PolycrystalJob,
)


def _make_card(title: str, subtitle: str | None = None) -> tuple[QFrame, QVBoxLayout]:
    card = QFrame()
    card.setObjectName("Card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(16, 16, 16, 16)
    layout.setSpacing(12)

    header = QLabel(title)
    header.setObjectName("SectionHeader")
    layout.addWidget(header)

    if subtitle:
        cap = QLabel(subtitle)
        cap.setObjectName("CaptionText")
        cap.setWordWrap(True)
        layout.addWidget(cap)

    return card, layout


def _make_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("FieldLabel")
    return lbl


def _wrap_scroll(content: QWidget) -> QScrollArea:
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setWidget(content)
    return scroll


class _PathRow(QWidget):
    """Reusable path input with Browse button."""

    def __init__(self, placeholder: str, *, directory: bool = False, default: str = "") -> None:
        super().__init__()
        self._directory = directory
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        self.line_edit = QLineEdit(default)
        self.line_edit.setObjectName("PathInput")
        self.line_edit.setPlaceholderText(placeholder)
        self.line_edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self.browse_btn = QPushButton("Browse")
        self.browse_btn.setObjectName("SecondaryButton")
        self.browse_btn.clicked.connect(self._browse)

        row.addWidget(self.line_edit, 1)
        row.addWidget(self.browse_btn)

    def _browse(self) -> None:
        start = self.line_edit.text().strip() or str(Path.cwd())
        if self._directory:
            chosen = QFileDialog.getExistingDirectory(self, "Select Output Directory", start)
        else:
            chosen, _ = QFileDialog.getOpenFileName(
                self,
                "Select Atom / Dump File",
                start,
                "Atom & Dump Files (*.dat *.dump *.dmp *);;All Files (*)",
            )
        if chosen:
            self.line_edit.setText(chosen)

    def text(self) -> str:
        return self.line_edit.text().strip()

    def set_text(self, value: str) -> None:
        self.line_edit.setText(value)


class PolycrystalView(QWidget):
    run_requested = pyqtSignal()
    handoff_requested = pyqtSignal(Path)

    def __init__(self) -> None:
        super().__init__()
        self._last_output: Path | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)

        title = QLabel("1. Polycrystal Generator")
        title.setObjectName("PageTitle")
        subtitle = QLabel(
            "Generate a 3D polycrystalline atomic structure (allatoms.dat) for LAMMPS relaxation or Stage 2."
        )
        subtitle.setObjectName("CaptionText")
        subtitle.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(subtitle)

        card, card_layout = _make_card("Crystal & Grain Parameters")
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(10)

        self.a0_spin = QDoubleSpinBox()
        self.a0_spin.setRange(0.1, 100.0)
        self.a0_spin.setDecimals(3)
        self.a0_spin.setSingleStep(0.1)
        self.a0_spin.setValue(3.3)

        self.d_spin = QDoubleSpinBox()
        self.d_spin.setRange(1.0, 10000.0)
        self.d_spin.setDecimals(2)
        self.d_spin.setSingleStep(5.0)
        self.d_spin.setValue(80.0)

        self.d_per_spin = QDoubleSpinBox()
        self.d_per_spin.setRange(0.0, 1000.0)
        self.d_per_spin.setDecimals(2)
        self.d_per_spin.setValue(0.0)

        self.n_lat_spin = QSpinBox()
        self.n_lat_spin.setRange(1, 50)
        self.n_lat_spin.setValue(2)

        self.nbase_combo = QComboBox()
        self.nbase_combo.addItem("BCC (2 atoms/cell)", 2)
        self.nbase_combo.addItem("FCC (4 atoms/cell)", 4)
        self.nbase_combo.addItem("Simple Cubic (1 atom/cell)", 1)

        self.seed_strategy_combo = QComboBox()
        self.seed_strategy_combo.addItem("FCC Lattice + Noise (2)", 2)
        self.seed_strategy_combo.addItem("Random Seeds (1)", 1)
        self.seed_strategy_combo.addItem("BCC Lattice + Noise (3)", 3)

        self.mode_clr_spin = QSpinBox()
        self.mode_clr_spin.setRange(0, 2)
        self.mode_clr_spin.setValue(2)

        self.rng_seed_spin = QSpinBox()
        self.rng_seed_spin.setRange(0, 2_147_483_647)
        self.rng_seed_spin.setValue(12345)

        self.max_grains_spin = QSpinBox()
        self.max_grains_spin.setRange(0, 100_000)
        self.max_grains_spin.setSpecialValueText("Unlimited")
        self.max_grains_spin.setValue(0)

        fields = [
            ("Lattice Constant a0 (Å)", self.a0_spin),
            ("Grain Diameter d (Å)", self.d_spin),
            ("Precipitate Diameter d_per (Å)", self.d_per_spin),
            ("Lattice Grains (n_lat_grains)", self.n_lat_spin),
            ("Crystal Structure", self.nbase_combo),
            ("Seed Strategy", self.seed_strategy_combo),
            ("Clearing Mode (mode_per_clr)", self.mode_clr_spin),
            ("Random Seed", self.rng_seed_spin),
            ("Max Grains", self.max_grains_spin),
        ]
        for idx, (lbl, widget) in enumerate(fields):
            r, c = divmod(idx, 2)
            grid.addWidget(_make_label(lbl), r * 2, c)
            grid.addWidget(widget, r * 2 + 1, c)

        card_layout.addLayout(grid)
        layout.addWidget(card)

        out_card, out_layout = _make_card("Output Location")
        self.output_dir = _PathRow("Output folder for allatoms.dat", directory=True, default="output/polycrystal")
        out_layout.addWidget(_make_label("Output Directory"))
        out_layout.addWidget(self.output_dir)
        layout.addWidget(out_card)

        actions = QHBoxLayout()
        actions.setSpacing(10)
        self.run_btn = QPushButton("Run Polycrystal")
        self.run_btn.setObjectName("PrimaryButton")
        self.run_btn.clicked.connect(self.run_requested.emit)

        self.handoff_btn = QPushButton("Send Output to Stage 2")
        self.handoff_btn.setObjectName("SecondaryButton")
        self.handoff_btn.setEnabled(False)
        self.handoff_btn.clicked.connect(self._emit_handoff)

        actions.addWidget(self.run_btn)
        actions.addWidget(self.handoff_btn)
        actions.addStretch(1)
        layout.addLayout(actions)
        layout.addStretch(1)

        outer.addWidget(_wrap_scroll(body))

    def _emit_handoff(self) -> None:
        if self._last_output is not None:
            self.handoff_requested.emit(self._last_output)

    def set_last_output(self, path: Path) -> None:
        self._last_output = path
        self.handoff_btn.setEnabled(True)

    def set_busy(self, busy: bool) -> None:
        self.run_btn.setEnabled(not busy)

    def build_job(self) -> PolycrystalJob:
        return PolycrystalJob(
            a0=self.a0_spin.value(),
            d=self.d_spin.value(),
            d_per=self.d_per_spin.value(),
            n_lat_grains=self.n_lat_spin.value(),
            key_seed=int(self.seed_strategy_combo.currentData()),
            nbase=int(self.nbase_combo.currentData()),
            mode_per_clr=self.mode_clr_spin.value(),
            seed=self.rng_seed_spin.value(),
            max_grains=self.max_grains_spin.value() or None,
            output_dir=Path(self.output_dir.text() or "output/polycrystal"),
        )


class IntersectionsView(QWidget):
    run_requested = pyqtSignal()
    handoff_requested = pyqtSignal(Path)

    def __init__(self) -> None:
        super().__init__()
        self._last_output: Path | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)

        title = QLabel("2. Intersections & Vacancies")
        title.setObjectName("PageTitle")
        subtitle = QLabel(
            "Insert interstitials and vacancies into a LAMMPS dump/atom file and write addiv.dat."
        )
        subtitle.setObjectName("CaptionText")
        subtitle.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(subtitle)

        io_card, io_layout = _make_card("Input & Output Files")
        self.input_file = _PathRow("Path to atom/dump file (e.g. stp.dmp.1 or relaxed dump)")
        self.output_dir = _PathRow("Output folder for addiv.dat", directory=True, default="output/intersections")
        io_layout.addWidget(_make_label("Input Atom / Dump File"))
        io_layout.addWidget(self.input_file)
        io_layout.addWidget(_make_label("Output Directory"))
        io_layout.addWidget(self.output_dir)
        layout.addWidget(io_card)

        param_card, param_layout = _make_card("Defect Insertion Parameters")
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(10)

        self.rcell_spin = QDoubleSpinBox()
        self.rcell_spin.setRange(0.1, 500.0)
        self.rcell_spin.setDecimals(2)
        self.rcell_spin.setValue(4.0)

        self.cnt_max_spin = QDoubleSpinBox()
        self.cnt_max_spin.setRange(0.0, 1000.0)
        self.cnt_max_spin.setDecimals(2)
        self.cnt_max_spin.setValue(4.0)

        self.naddi_spin = QSpinBox()
        self.naddi_spin.setRange(0, 100_000)
        self.naddi_spin.setValue(2)

        self.raddi_spin = QDoubleSpinBox()
        self.raddi_spin.setRange(0.01, 100.0)
        self.raddi_spin.setDecimals(3)
        self.raddi_spin.setValue(0.9)

        self.naddv_spin = QSpinBox()
        self.naddv_spin.setRange(0, 100_000)
        self.naddv_spin.setValue(2)

        fields = [
            ("Cell Cutoff rcell (Å)", self.rcell_spin),
            ("Max Centrosymmetry cnt_max", self.cnt_max_spin),
            ("Interstitials Count (addi n_i)", self.naddi_spin),
            ("Interstitial Radius (addi r_i)", self.raddi_spin),
            ("Vacancies Count (addv n_v)", self.naddv_spin),
        ]
        for idx, (lbl, widget) in enumerate(fields):
            r, c = divmod(idx, 2)
            grid.addWidget(_make_label(lbl), r * 2, c)
            grid.addWidget(widget, r * 2 + 1, c)
        param_layout.addLayout(grid)

        flags_row = QHBoxLayout()
        flags_row.setSpacing(16)
        self.pbc_x = QCheckBox("PBC X")
        self.pbc_y = QCheckBox("PBC Y")
        self.pbc_z = QCheckBox("PBC Z")
        self.pbc_x.setChecked(True)
        self.pbc_y.setChecked(True)
        self.pbc_z.setChecked(True)
        self.no_vel_cb = QCheckBox("Disable velocities (v)")
        self.dmp_cb = QCheckBox("Dump mode (dmp)")
        self.debug_cb = QCheckBox("Debug (d)")
        for cb in (self.pbc_x, self.pbc_y, self.pbc_z, self.no_vel_cb, self.dmp_cb, self.debug_cb):
            flags_row.addWidget(cb)
        flags_row.addStretch(1)
        param_layout.addLayout(flags_row)
        layout.addWidget(param_card)

        actions = QHBoxLayout()
        actions.setSpacing(10)
        self.run_btn = QPushButton("Run Intersections")
        self.run_btn.setObjectName("PrimaryButton")
        self.run_btn.clicked.connect(self.run_requested.emit)

        self.handoff_btn = QPushButton("Send Output to Stage 3")
        self.handoff_btn.setObjectName("SecondaryButton")
        self.handoff_btn.setEnabled(False)
        self.handoff_btn.clicked.connect(self._emit_handoff)

        actions.addWidget(self.run_btn)
        actions.addWidget(self.handoff_btn)
        actions.addStretch(1)
        layout.addLayout(actions)
        layout.addStretch(1)

        outer.addWidget(_wrap_scroll(body))

    def _emit_handoff(self) -> None:
        if self._last_output is not None:
            self.handoff_requested.emit(self._last_output)

    def set_input_file(self, path: str) -> None:
        self.input_file.set_text(path)

    def input_file_text(self) -> str:
        return self.input_file.text()

    def set_last_output(self, path: Path) -> None:
        self._last_output = path
        self.handoff_btn.setEnabled(True)

    def set_busy(self, busy: bool) -> None:
        self.run_btn.setEnabled(not busy)

    def build_job(self) -> IntersectionsJob:
        return IntersectionsJob(
            input_file=Path(self.input_file.text()),
            output_dir=Path(self.output_dir.text() or "output/intersections"),
            rcell=self.rcell_spin.value(),
            n_interstitials=self.naddi_spin.value(),
            r_interstitial=self.raddi_spin.value(),
            n_vacancies=self.naddv_spin.value(),
            cnt_max=self.cnt_max_spin.value(),
            pbc=(self.pbc_x.isChecked(), self.pbc_y.isChecked(), self.pbc_z.isChecked()),
            disable_velocities=self.no_vel_cb.isChecked(),
            dump_mode=self.dmp_cb.isChecked(),
            debug=self.debug_cb.isChecked(),
        )


class GrainAnalysisView(QWidget):
    run_requested = pyqtSignal()
    handoff_requested = pyqtSignal(Path)

    def __init__(self) -> None:
        super().__init__()
        self._last_output: Path | None = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)

        title = QLabel("3. Grain Boundary Analysis")
        title.setObjectName("PageTitle")
        subtitle = QLabel(
            "Identify grain boundaries and triple junctions, and track atom movement across one or multiple snapshots."
        )
        subtitle.setObjectName("CaptionText")
        subtitle.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(subtitle)

        # Input mode card
        in_card, in_layout = _make_card(
            "Input Snapshots",
            "Use Multi-File List to queue arbitrary atom/dump files in time order, or Step Pattern for numbered series.",
        )

        mode_row = QHBoxLayout()
        mode_row.setSpacing(16)
        self.files_radio = QRadioButton("Multi-File List")
        self.pattern_radio = QRadioButton("Step Pattern ({step})")
        self.files_radio.setChecked(True)
        self.files_radio.toggled.connect(self._sync_mode_visibility)
        mode_row.addWidget(self.files_radio)
        mode_row.addWidget(self.pattern_radio)
        mode_row.addStretch(1)
        in_layout.addLayout(mode_row)

        # Multi-file container
        self._files_container = QWidget()
        files_layout = QVBoxLayout(self._files_container)
        files_layout.setContentsMargins(0, 0, 0, 0)
        files_layout.setSpacing(8)

        self.file_list = QListWidget()
        self.file_list.setMinimumHeight(120)
        self.file_list.setMaximumHeight(180)
        files_layout.addWidget(self.file_list)

        list_btns = QHBoxLayout()
        list_btns.setSpacing(8)
        self.add_files_btn = QPushButton("Add Files...")
        self.add_files_btn.setObjectName("SecondaryButton")
        self.add_files_btn.clicked.connect(self._add_files)

        self.up_btn = QPushButton("Move Up")
        self.up_btn.setObjectName("GhostButton")
        self.up_btn.clicked.connect(lambda: self._move_selected(-1))

        self.down_btn = QPushButton("Move Down")
        self.down_btn.setObjectName("GhostButton")
        self.down_btn.clicked.connect(lambda: self._move_selected(1))

        self.remove_btn = QPushButton("Remove")
        self.remove_btn.setObjectName("GhostButton")
        self.remove_btn.clicked.connect(self._remove_selected)

        self.clear_btn = QPushButton("Clear")
        self.clear_btn.setObjectName("GhostButton")
        self.clear_btn.clicked.connect(self.file_list.clear)

        for btn in (self.add_files_btn, self.up_btn, self.down_btn, self.remove_btn, self.clear_btn):
            list_btns.addWidget(btn)
        list_btns.addStretch(1)
        files_layout.addLayout(list_btns)
        in_layout.addWidget(self._files_container)

        # Pattern container
        self._pattern_container = QWidget()
        pat_grid = QGridLayout(self._pattern_container)
        pat_grid.setContentsMargins(0, 0, 0, 0)
        pat_grid.setHorizontalSpacing(16)
        pat_grid.setVerticalSpacing(8)

        self.pattern_edit = QLineEdit("stp.dmp.{step}")
        self.pattern_edit.setObjectName("PathInput")
        self.start_step_spin = QSpinBox()
        self.start_step_spin.setRange(0, 1_000_000)
        self.start_step_spin.setValue(1)
        self.end_step_spin = QSpinBox()
        self.end_step_spin.setRange(0, 1_000_000)
        self.end_step_spin.setValue(1)
        self.resume_cb = QCheckBox("Resume from existing checkpoint")

        pat_grid.addWidget(_make_label("File Pattern"), 0, 0, 1, 2)
        pat_grid.addWidget(self.pattern_edit, 1, 0, 1, 2)
        pat_grid.addWidget(_make_label("Start Step"), 2, 0)
        pat_grid.addWidget(_make_label("End Step"), 2, 1)
        pat_grid.addWidget(self.start_step_spin, 3, 0)
        pat_grid.addWidget(self.end_step_spin, 3, 1)
        pat_grid.addWidget(self.resume_cb, 4, 0, 1, 2)
        in_layout.addWidget(self._pattern_container)
        self._pattern_container.setVisible(False)

        self.output_dir = _PathRow("Output directory", directory=True, default="output/grain_analysis")
        in_layout.addWidget(_make_label("Output Directory"))
        in_layout.addWidget(self.output_dir)
        layout.addWidget(in_card)

        # Analysis parameters card
        param_card, param_layout = _make_card("Analysis Parameters")
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(10)

        self.grain_cutoff_spin = QDoubleSpinBox()
        self.grain_cutoff_spin.setRange(0.1, 100.0)
        self.grain_cutoff_spin.setValue(3.0)

        self.bulk_cnt_spin = QDoubleSpinBox()
        self.bulk_cnt_spin.setRange(0.0, 1000.0)
        self.bulk_cnt_spin.setValue(3.0)

        self.min_atoms_spin = QSpinBox()
        self.min_atoms_spin.setRange(1, 10_000_000)
        self.min_atoms_spin.setValue(1000)

        self.gb_cutoff_spin = QDoubleSpinBox()
        self.gb_cutoff_spin.setRange(0.1, 200.0)
        self.gb_cutoff_spin.setValue(10.0)

        self.cnt_prop_edit = QLineEdit("c_cnt")

        fields = [
            ("Grain Neighbor Cutoff (Å)", self.grain_cutoff_spin),
            ("Bulk Centrosymmetry Max", self.bulk_cnt_spin),
            ("Minimum Grain Atoms", self.min_atoms_spin),
            ("Grain Boundary Cutoff (Å)", self.gb_cutoff_spin),
            ("Centrosymmetry Property", self.cnt_prop_edit),
        ]
        for idx, (lbl, widget) in enumerate(fields):
            r, c = divmod(idx, 2)
            grid.addWidget(_make_label(lbl), r * 2, c)
            grid.addWidget(widget, r * 2 + 1, c)
        param_layout.addLayout(grid)

        opts_row = QHBoxLayout()
        opts_row.setSpacing(16)
        self.export_dump_cb = QCheckBox("Export annotated dumps")
        self.export_dump_cb.setChecked(True)
        self.legacy_txt_cb = QCheckBox("Write legacy text reports")
        self.legacy_txt_cb.setChecked(True)
        self.markers_cb = QCheckBox("Enable fiducial markers")
        for cb in (self.export_dump_cb, self.legacy_txt_cb, self.markers_cb):
            opts_row.addWidget(cb)
        opts_row.addStretch(1)
        param_layout.addLayout(opts_row)
        layout.addWidget(param_card)

        actions = QHBoxLayout()
        actions.setSpacing(10)
        self.run_btn = QPushButton("Run Grain Analysis")
        self.run_btn.setObjectName("PrimaryButton")
        self.run_btn.clicked.connect(self.run_requested.emit)

        self.handoff_btn = QPushButton("Send Output to Stage 4")
        self.handoff_btn.setObjectName("SecondaryButton")
        self.handoff_btn.setEnabled(False)
        self.handoff_btn.clicked.connect(self._emit_handoff)

        actions.addWidget(self.run_btn)
        actions.addWidget(self.handoff_btn)
        actions.addStretch(1)
        layout.addLayout(actions)
        layout.addStretch(1)

        outer.addWidget(_wrap_scroll(body))

    def _sync_mode_visibility(self) -> None:
        is_files = self.files_radio.isChecked()
        self._files_container.setVisible(is_files)
        self._pattern_container.setVisible(not is_files)

    def _add_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Atom / Dump Snapshots",
            str(Path.cwd()),
            "Atom & Dump Files (*.dat *.dump *.dmp *);;All Files (*)",
        )
        for path in files:
            self.add_input_file(path)

    def add_input_file(self, path: str) -> None:
        existing = set(self.selected_files())
        if path and path not in existing:
            self.file_list.addItem(path)

    def selected_files(self) -> list[str]:
        return [self.file_list.item(i).text() for i in range(self.file_list.count())]

    def _remove_selected(self) -> None:
        for item in self.file_list.selectedItems():
            self.file_list.takeItem(self.file_list.row(item))

    def _move_selected(self, delta: int) -> None:
        row = self.file_list.currentRow()
        if row < 0:
            return
        target = row + delta
        if 0 <= target < self.file_list.count():
            item = self.file_list.takeItem(row)
            self.file_list.insertItem(target, item)
            self.file_list.setCurrentRow(target)

    def _emit_handoff(self) -> None:
        if self._last_output is not None:
            self.handoff_requested.emit(self._last_output)

    def set_last_output(self, path: Path) -> None:
        self._last_output = path
        self.handoff_btn.setEnabled(True)

    def set_busy(self, busy: bool) -> None:
        self.run_btn.setEnabled(not busy)

    def build_job(self) -> GrainAnalysisJob:
        return GrainAnalysisJob(
            mode="files" if self.files_radio.isChecked() else "pattern",
            input_files=tuple(Path(p) for p in self.selected_files()),
            input_pattern=self.pattern_edit.text().strip(),
            start_step=self.start_step_spin.value(),
            end_step=self.end_step_spin.value(),
            resume=self.resume_cb.isChecked(),
            output_dir=Path(self.output_dir.text() or "output/grain_analysis"),
            cnt_property=self.cnt_prop_edit.text().strip() or "c_cnt",
            grain_cutoff=self.grain_cutoff_spin.value(),
            bulk_cnt_max=self.bulk_cnt_spin.value(),
            min_atoms=self.min_atoms_spin.value(),
            gb_cutoff=self.gb_cutoff_spin.value(),
            export_dump=self.export_dump_cb.isChecked(),
            legacy_text_outputs=self.legacy_txt_cb.isChecked(),
            enable_markers=self.markers_cb.isChecked(),
        )


class MobileDislocationsView(QWidget):
    run_requested = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)

        title = QLabel("4. Mobile Dislocations")
        title.setObjectName("PageTitle")
        subtitle = QLabel(
            "Compare paired LAMMPS dump files using periodic KD-tree clustering (no OVITO required). "
            "Appends group, dx, dy, dz, displacement columns and writes moving_dislocations_count.txt."
        )
        subtitle.setObjectName("CaptionText")
        subtitle.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(subtitle)

        # Input mode card
        in_card, in_layout = _make_card(
            "Dump Pair Source",
            "Compare one explicit initial/final pair, or batch-scan a folder of processed or raw .gz dump pairs.",
        )

        mode_row = QHBoxLayout()
        mode_row.setSpacing(16)
        self.single_radio = QRadioButton("Single Pair")
        self.processed_radio = QRadioButton("Folder (Processed In-Place)")
        self.gz_raw_radio = QRadioButton("Folder (Raw .gz)")
        self.single_radio.setChecked(True)
        for rb in (self.single_radio, self.processed_radio, self.gz_raw_radio):
            rb.toggled.connect(self._sync_mode_visibility)
            mode_row.addWidget(rb)
        mode_row.addStretch(1)
        in_layout.addLayout(mode_row)

        # Single-pair inputs
        self._single_container = QWidget()
        single_layout = QVBoxLayout(self._single_container)
        single_layout.setContentsMargins(0, 0, 0, 0)
        single_layout.setSpacing(8)

        self.initial_file = _PathRow("Initial/reference dump file (old positions)")
        self.final_file = _PathRow("Final dump file (new positions)")
        self.output_file = _PathRow(
            "Output annotated dump file",
            default="output/mobile_dislocations/stp.dmp.group.out",
        )
        single_layout.addWidget(_make_label("Initial Dump File"))
        single_layout.addWidget(self.initial_file)
        single_layout.addWidget(_make_label("Final Dump File"))
        single_layout.addWidget(self.final_file)
        single_layout.addWidget(_make_label("Output Dump File"))
        single_layout.addWidget(self.output_file)
        in_layout.addWidget(self._single_container)

        # Folder-scan input
        self._folder_container = QWidget()
        folder_layout = QVBoxLayout(self._folder_container)
        folder_layout.setContentsMargins(0, 0, 0, 0)
        folder_layout.setSpacing(8)
        self.folder_path = _PathRow("Folder containing stp.dmp.d.* and stp.dmp.* pairs", directory=True)
        folder_layout.addWidget(_make_label("Dump Folder"))
        folder_layout.addWidget(self.folder_path)
        in_layout.addWidget(self._folder_container)
        self._folder_container.setVisible(False)

        layout.addWidget(in_card)

        # Clustering thresholds card
        param_card, param_layout = _make_card("Clustering Parameters")
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(10)

        self.r_min_spin = QDoubleSpinBox()
        self.r_min_spin.setRange(0.0, 100.0)
        self.r_min_spin.setDecimals(2)
        self.r_min_spin.setSingleStep(0.1)
        self.r_min_spin.setValue(0.8)

        self.r_max_spin = QDoubleSpinBox()
        self.r_max_spin.setRange(0.1, 1000.0)
        self.r_max_spin.setDecimals(2)
        self.r_max_spin.setSingleStep(0.5)
        self.r_max_spin.setValue(5.0)

        self.cutoff_spin = QDoubleSpinBox()
        self.cutoff_spin.setRange(0.1, 100.0)
        self.cutoff_spin.setDecimals(2)
        self.cutoff_spin.setSingleStep(0.25)
        self.cutoff_spin.setValue(3.0)

        self.cos_theta_spin = QDoubleSpinBox()
        self.cos_theta_spin.setRange(0.0, 0.999)
        self.cos_theta_spin.setDecimals(3)
        self.cos_theta_spin.setSingleStep(0.02)
        self.cos_theta_spin.setValue(0.9)

        self.min_atoms_spin = QSpinBox()
        self.min_atoms_spin.setRange(1, 100_000)
        self.min_atoms_spin.setValue(6)

        fields = [
            ("Min Displacement R_min (Å)", self.r_min_spin),
            ("Max Displacement R_max (Å)", self.r_max_spin),
            ("Neighbor Cutoff D (Å)", self.cutoff_spin),
            ("Direction Alignment |cos θ|", self.cos_theta_spin),
            ("Min Atoms per Dislocation N", self.min_atoms_spin),
        ]
        for idx, (lbl, widget) in enumerate(fields):
            r, c = divmod(idx, 2)
            grid.addWidget(_make_label(lbl), r * 2, c)
            grid.addWidget(widget, r * 2 + 1, c)
        param_layout.addLayout(grid)
        layout.addWidget(param_card)

        actions = QHBoxLayout()
        self.run_btn = QPushButton("Run Mobile Dislocations")
        self.run_btn.setObjectName("PrimaryButton")
        self.run_btn.clicked.connect(self.run_requested.emit)
        actions.addWidget(self.run_btn)
        actions.addStretch(1)
        layout.addLayout(actions)
        layout.addStretch(1)

        outer.addWidget(_wrap_scroll(body))

    def _sync_mode_visibility(self) -> None:
        is_single = self.single_radio.isChecked()
        self._single_container.setVisible(is_single)
        self._folder_container.setVisible(not is_single)

    def set_folder(self, path: str) -> None:
        self.processed_radio.setChecked(True)
        self.folder_path.set_text(path)

    def folder_text(self) -> str:
        return self.folder_path.text()

    def set_busy(self, busy: bool) -> None:
        self.run_btn.setEnabled(not busy)

    def build_job(self) -> MobileDislocationJob:
        if self.single_radio.isChecked():
            mode = "single"
        elif self.gz_raw_radio.isChecked():
            mode = "gz_raw_folder"
        else:
            mode = "processed_folder"

        return MobileDislocationJob(
            mode=mode,
            initial_file=Path(self.initial_file.text()),
            final_file=Path(self.final_file.text()),
            output_file=Path(self.output_file.text() or "output/mobile_dislocations/stp.dmp.group.out"),
            folder=Path(self.folder_path.text()),
            r_min=self.r_min_spin.value(),
            r_max=self.r_max_spin.value(),
            neighbor_cutoff=self.cutoff_spin.value(),
            cos_theta_max=self.cos_theta_spin.value(),
            min_atoms=self.min_atoms_spin.value(),
        )
