"""Unit tests for GUI job models, validation, command builders, and PyQt6 UI."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from gui.models import (
    GrainAnalysisJob,
    IntersectionsJob,
    MobileDislocationJob,
    PolycrystalJob,
    ValidationError,
    build_grain_analysis_configs,
    build_intersections_argv,
    build_mobile_dislocation_config,
    build_polycrystal_config,
)
from gui.ui.main_window import MainWindow


class TestPolycrystalJob(unittest.TestCase):
    def test_valid_job_builds_polycrystal_config(self) -> None:
        job = PolycrystalJob(
            a0=3.5,
            d=60.0,
            d_per=0.0,
            n_lat_grains=2,
            key_seed=2,
            nbase=4,
            mode_per_clr=2,
            seed=42,
            output_dir=Path("out_poly"),
        )
        cfg = build_polycrystal_config(job)
        self.assertEqual(cfg.a0, 3.5)
        self.assertEqual(cfg.a02, 3.5)
        self.assertEqual(cfg.ab0, 3.5)
        self.assertEqual(cfg.d, 60.0)
        self.assertEqual(cfg.nbase, 4)
        self.assertEqual(cfg.seed, 42)
        self.assertEqual(cfg.output_dir, Path("out_poly"))

    def test_non_positive_a0_raises_validation_error(self) -> None:
        job = PolycrystalJob(a0=0.0, output_dir=Path("out_poly"))
        with self.assertRaises(ValidationError):
            build_polycrystal_config(job)

    def test_max_grains_propagates_and_validates(self) -> None:
        cfg = build_polycrystal_config(PolycrystalJob(max_grains=8, output_dir=Path("out_poly")))
        self.assertEqual(cfg.max_grains, 8)
        with self.assertRaises(ValidationError):
            build_polycrystal_config(PolycrystalJob(max_grains=0, output_dir=Path("out_poly")))


SAMPLE_DUMP = (
    "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\n"
    "ITEM: BOX BOUNDS pp pp pp\n0 10\n0 10\n0 10\n"
    "ITEM: ATOMS id type x y z c_cnt\n1 1 0.0 0.0 0.0 5.0\n"
)


class TestIntersectionsJob(unittest.TestCase):
    def test_valid_job_builds_cli_argv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "stp.dmp.1"
            inp.write_text(SAMPLE_DUMP)
            job = IntersectionsJob(
                input_file=inp,
                output_dir=Path(tmp),
                rcell=4.0,
                n_interstitials=2,
                r_interstitial=0.9,
                n_vacancies=2,
                cnt_max=4.0,
                pbc=(True, True, False),
                disable_velocities=True,
                dump_mode=False,
                debug=True,
            )
            argv = build_intersections_argv(job)
            self.assertEqual(argv[0], str(inp.resolve()))
            self.assertIn("rcell", argv)
            self.assertEqual(argv[argv.index("rcell") + 1], "4.0")
            self.assertIn("addi", argv)
            self.assertIn("addv", argv)
            self.assertIn("pbc", argv)
            pbc_idx = argv.index("pbc")
            self.assertEqual(argv[pbc_idx + 1 : pbc_idx + 4], ["1", "1", "0"])
            self.assertIn("v", argv)
            self.assertIn("d", argv)

    def test_missing_input_file_raises_validation_error(self) -> None:
        job = IntersectionsJob(
            input_file=Path("nonexistent_atoms.dat"),
            output_dir=Path("."),
            rcell=4.0,
        )
        with self.assertRaises(ValidationError):
            build_intersections_argv(job)

    def test_non_positive_rcell_raises_validation_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "stp.dmp.1"
            inp.write_text(SAMPLE_DUMP)
            job = IntersectionsJob(input_file=inp, output_dir=Path(tmp), rcell=0.0)
            with self.assertRaises(ValidationError):
                build_intersections_argv(job)


class TestGrainAnalysisJob(unittest.TestCase):
    def test_file_list_mode_creates_resumed_step_configs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            f1 = Path(tmp) / "atom_0.dat"
            f2 = Path(tmp) / "atom_1.dat"
            f1.write_text("a")
            f2.write_text("b")
            job = GrainAnalysisJob(
                mode="files",
                input_files=(f1, f2),
                output_dir=Path(tmp) / "out",
            )
            configs = build_grain_analysis_configs(job)
            self.assertEqual(len(configs), 2)
            self.assertEqual(configs[0].start_step, 1)
            self.assertEqual(configs[0].end_step, 1)
            self.assertFalse(configs[0].resume)
            self.assertEqual(configs[1].start_step, 2)
            self.assertEqual(configs[1].end_step, 2)
            self.assertTrue(configs[1].resume)
            self.assertEqual(configs[0].input_pattern.format(step=1), str(f1))
            self.assertEqual(configs[1].input_pattern.format(step=2), str(f2))

    def test_pattern_mode_validates_step_order(self) -> None:
        job = GrainAnalysisJob(
            mode="pattern",
            input_pattern="stp.dmp.{step}",
            start_step=5,
            end_step=2,
            output_dir=Path("out"),
        )
        with self.assertRaises(ValidationError):
            build_grain_analysis_configs(job)

    def test_empty_file_list_raises_validation_error(self) -> None:
        job = GrainAnalysisJob(mode="files", input_files=(), output_dir=Path("out"))
        with self.assertRaises(ValidationError):
            build_grain_analysis_configs(job)


class TestMobileDislocationJob(unittest.TestCase):
    def test_single_pair_validates_files_and_builds_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            init_f = root / "stp.dmp.d.1"
            final_f = root / "stp.dmp.1"
            init_f.write_text(SAMPLE_DUMP)
            final_f.write_text(SAMPLE_DUMP)
            job = MobileDislocationJob(
                mode="single",
                initial_file=init_f,
                final_file=final_f,
                output_file=root / "out.dmp",
                r_min=0.8,
                r_max=5.0,
                neighbor_cutoff=3.0,
                cos_theta_max=0.9,
                min_atoms=6,
            )
            cfg = build_mobile_dislocation_config(job)
            self.assertEqual(cfg.r_min, 0.8)
            self.assertEqual(cfg.r_max, 5.0)
            self.assertEqual(cfg.min_atoms, 6)

    def test_invalid_thresholds_raise_validation_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            job = MobileDislocationJob(
                mode="processed_folder",
                folder=Path(tmp),
                r_min=5.0,
                r_max=2.0,
            )
            with self.assertRaises(ValidationError):
                build_mobile_dislocation_config(job)

    def test_missing_folder_raises_validation_error(self) -> None:
        job = MobileDislocationJob(mode="gz_raw_folder", folder=Path("no_such_dir_12345"))
        with self.assertRaises(ValidationError):
            build_mobile_dislocation_config(job)


class TestMainWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_window_navigation_and_stage_handoff(self) -> None:
        win = MainWindow()
        self.assertGreaterEqual(win.minimumWidth(), 960)
        self.assertGreaterEqual(win.minimumHeight(), 600)
        self.assertEqual(win.current_stage_index(), 0)

        win.select_stage(1)
        self.assertEqual(win.current_stage_index(), 1)

        sample_path = Path("allatoms.dat")
        win.handoff_to_intersections(sample_path)
        self.assertEqual(win.current_stage_index(), 1)
        self.assertEqual(win.intersections_view.input_file_text(), str(sample_path))

        win.handoff_to_grain_analysis(Path("addiv.dat"))
        self.assertEqual(win.current_stage_index(), 2)
        self.assertIn(str(Path("addiv.dat")), win.grain_view.selected_files())

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            win.handoff_to_mobile_dislocations(tmp_dir)
            self.assertEqual(win.current_stage_index(), 3)
            self.assertEqual(win.mobile_disloc_view.folder_text(), str(tmp_dir))
        win.close()

    def test_invalid_mobile_dislocations_run_shows_inline_banner(self) -> None:
        win = MainWindow()
        win.select_stage(3)
        win.trigger_mobile_dislocations_run()
        self.assertTrue(win.banner_is_visible())
        self.assertIn("not found", win.banner_text().lower())
        win.close()

    def test_invalid_run_shows_inline_banner_without_crashing(self) -> None:
        win = MainWindow()
        win.select_stage(1)
        win.intersections_view.set_input_file("does_not_exist_12345.dat")
        win.trigger_intersections_run()
        self.assertTrue(win.banner_is_visible())
        self.assertIn("not found", win.banner_text().lower())
        win.close()


if __name__ == "__main__":
    unittest.main()
