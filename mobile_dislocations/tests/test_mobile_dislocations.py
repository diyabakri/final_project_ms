"""Unit and integration tests for mobile_dislocations."""

from __future__ import annotations

import gzip
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mobile_dislocations import (
    BoxBounds,
    MobileDislocationConfig,
    MobileDislocationDetector,
    MobileDislocationPipeline,
    apply_minimum_image,
    convert_positions_to_cartesian,
    infer_cycle_from_filename,
    parse_box_bounds,
    read_dump,
)
from mobile_dislocations.cli import main as cli_main


def _make_dump(
    atoms: list[tuple[int, int, float, float, float]],
    box_lo: tuple[float, float, float] = (0.0, 0.0, 0.0),
    box_hi: tuple[float, float, float] = (50.0, 50.0, 50.0),
    scaled: bool = False,
) -> str:
    cols = "id type xs ys zs" if scaled else "id type x y z"
    lines = [
        "ITEM: TIMESTEP\n",
        "0\n",
        "ITEM: NUMBER OF ATOMS\n",
        f"{len(atoms)}\n",
        "ITEM: BOX BOUNDS pp pp pp\n",
        f"{box_lo[0]} {box_hi[0]}\n",
        f"{box_lo[1]} {box_hi[1]}\n",
        f"{box_lo[2]} {box_hi[2]}\n",
        f"ITEM: ATOMS {cols}\n",
    ]
    for atom_id, atom_type, x, y, z in atoms:
        lines.append(f"{atom_id} {atom_type} {x} {y} {z}\n")
    return "".join(lines)


class TestPBCUtils(unittest.TestCase):
    def test_parse_box_bounds_extracts_lows_and_lengths(self) -> None:
        lines = [
            "ITEM: TIMESTEP\n",
            "0\n",
            "ITEM: BOX BOUNDS pp pp pp\n",
            "-10.0 30.0\n",
            "0.0 20.0\n",
            "5.0 25.0\n",
        ]
        box = parse_box_bounds(lines)
        self.assertEqual(box.lows, (-10.0, 0.0, 5.0))
        self.assertEqual(box.lengths, (40.0, 20.0, 20.0))

    def test_minimum_image_wraps_across_periodic_boundary(self) -> None:
        deltas = np.array([[19.0, -19.0, 1.5]], dtype=np.float64)
        wrapped = apply_minimum_image(deltas, (20.0, 20.0, 20.0))
        np.testing.assert_allclose(wrapped, [[-1.0, 1.0, 1.5]])

    def test_convert_scaled_coordinates_to_cartesian(self) -> None:
        box = BoxBounds(lows=(-5.0, 0.0, 10.0), lengths=(10.0, 20.0, 40.0))
        coords = np.array([[0.5, 0.25, 0.5]], dtype=np.float64)
        cart = convert_positions_to_cartesian(coords, ("xs", "ys", "zs"), box)
        np.testing.assert_allclose(cart, [[0.0, 5.0, 30.0]])


class TestMobileDislocationDetector(unittest.TestCase):
    def test_detects_single_coherent_cluster_and_ignores_small_or_excessive_moves(self) -> None:
        box = BoxBounds(lows=(0.0, 0.0, 0.0), lengths=(50.0, 50.0, 50.0))
        # 6 close atoms moving +2.0 in X -> valid dislocation (group 1)
        old_pos = np.array(
            [
                [10.0, 10.0, 10.0],
                [11.5, 10.0, 10.0],
                [13.0, 10.0, 10.0],
                [10.0, 11.5, 10.0],
                [11.5, 11.5, 10.0],
                [13.0, 11.5, 10.0],
                # 2 close atoms moving +2.0 in Y -> below N=6 -> group 0
                [30.0, 30.0, 30.0],
                [31.0, 30.0, 30.0],
                # 1 static atom -> below R_MIN -> group -10
                [40.0, 40.0, 40.0],
                # 1 atom moving +8.0 -> above R_MAX -> group -10
                [45.0, 45.0, 45.0],
            ],
            dtype=np.float64,
        )
        shifts = np.array(
            [
                [2.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.1, 0.0, 0.0],
                [8.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        new_pos = old_pos + shifts

        detector = MobileDislocationDetector(MobileDislocationConfig())
        res = detector.detect(old_pos, new_pos, box)

        self.assertEqual(res.dislocation_count, 1)
        self.assertEqual(res.atoms_per_dislocation, (6,))
        self.assertEqual(res.active_count, 8)
        np.testing.assert_array_equal(res.group_ids[:6], np.ones(6, dtype=np.int64))
        np.testing.assert_array_equal(res.group_ids[6:8], np.zeros(2, dtype=np.int64))
        np.testing.assert_array_equal(res.group_ids[8:], np.array([-10, -10], dtype=np.int64))

    def test_clusters_across_periodic_boundary_deterministically(self) -> None:
        box = BoxBounds(lows=(0.0, 0.0, 0.0), lengths=(20.0, 20.0, 20.0))
        # 6 atoms split across x=0 / x=20 boundary, all within 2A periodically
        old_pos = np.array(
            [
                [0.5, 5.0, 5.0],
                [1.5, 5.0, 5.0],
                [0.5, 6.5, 5.0],
                [19.5, 5.0, 5.0],
                [18.5, 5.0, 5.0],
                [19.5, 6.5, 5.0],
            ],
            dtype=np.float64,
        )
        # Move +1.5 in X (wrapping 19.5 -> 1.0)
        new_pos = np.mod(old_pos + np.array([1.5, 0.0, 0.0]), 20.0)

        detector = MobileDislocationDetector(MobileDislocationConfig())
        r1 = detector.detect(old_pos, new_pos, box)
        r2 = detector.detect(old_pos, new_pos, box)

        self.assertEqual(r1.dislocation_count, 1)
        self.assertEqual(r1.atoms_per_dislocation, (6,))
        np.testing.assert_array_equal(r1.group_ids, r2.group_ids)
        np.testing.assert_allclose(r1.displacements, r2.displacements)

    def test_config_validation_rejects_invalid_thresholds(self) -> None:
        with self.assertRaises(ValueError):
            MobileDislocationConfig(r_min=5.0, r_max=2.0)
        with self.assertRaises(ValueError):
            MobileDislocationConfig(neighbor_cutoff=0.0)
        with self.assertRaises(ValueError):
            MobileDislocationConfig(cos_theta_max=1.0)
        with self.assertRaises(ValueError):
            MobileDislocationConfig(min_atoms=0)


class TestPipelineAndCLI(unittest.TestCase):
    def _sample_pair_atoms(
        self,
    ) -> tuple[list[tuple[int, int, float, float, float]], list[tuple[int, int, float, float, float]]]:
        old_atoms = [
            (6, 1, 13.0, 11.5, 10.0),
            (1, 1, 10.0, 10.0, 10.0),
            (2, 1, 11.5, 10.0, 10.0),
            (3, 1, 13.0, 10.0, 10.0),
            (4, 1, 10.0, 11.5, 10.0),
            (5, 1, 11.5, 11.5, 10.0),
            (7, 1, 40.0, 40.0, 40.0),
        ]
        new_atoms = [
            (atom_id, atype, x + (2.0 if atom_id <= 6 else 0.0), y, z)
            for atom_id, atype, x, y, z in old_atoms
        ]
        return old_atoms, new_atoms

    def test_single_pair_mode_writes_annotated_dump_and_counts(self) -> None:
        old_atoms, new_atoms = self._sample_pair_atoms()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            init_path = root / "stp.dmp.d.10"
            final_path = root / "stp.dmp.10"
            out_path = root / "stp.dmp.group.10"

            init_path.write_text(_make_dump(old_atoms), encoding="utf-8")
            final_path.write_text(_make_dump(new_atoms), encoding="utf-8")

            pipeline = MobileDislocationPipeline(reporter=lambda _msg: None)
            counts = pipeline.run_single(init_path, final_path, out_path)

            self.assertEqual(len(counts), 1)
            self.assertEqual(counts[0].cycle, "10")
            self.assertEqual(counts[0].dislocation_count, 1)
            self.assertEqual(counts[0].atoms_per_dislocation, (6,))

            out_text = out_path.read_text(encoding="utf-8")
            self.assertIn("ITEM: ATOMS id type x y z group dx dy dz displacement", out_text)
            summary = (root / "moving_dislocations_count.txt").read_text(encoding="utf-8").strip()
            self.assertEqual(summary, "10,1,6")

    def test_gz_raw_folder_mode_and_cli(self) -> None:
        old_atoms, new_atoms = self._sample_pair_atoms()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with gzip.open(root / "stp.dmp.d.5.gz", "wt", encoding="utf-8") as f:
                f.write(_make_dump(old_atoms))
            with gzip.open(root / "stp.dmp.5.gz", "wt", encoding="utf-8") as f:
                f.write(_make_dump(new_atoms))

            rc = cli_main([str(root), "--scan-gz-raw"])
            self.assertEqual(rc, 0)
            self.assertTrue((root / "stp.dmp.group.5").is_file())
            summary = (root / "moving_dislocations_count.txt").read_text(encoding="utf-8").strip()
            self.assertEqual(summary, "5,1,6")

    def test_scaled_dump_round_trip(self) -> None:
        scaled_atoms = [(1, 1, 0.2, 0.4, 0.6)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scaled.dmp"
            path.write_text(
                _make_dump(scaled_atoms, box_lo=(0.0, 0.0, 0.0), box_hi=(10.0, 20.0, 30.0), scaled=True),
                encoding="utf-8",
            )
            frame = read_dump(path)
            np.testing.assert_allclose(frame.positions, [[2.0, 8.0, 18.0]])

    def test_infer_cycle_from_filename(self) -> None:
        self.assertEqual(infer_cycle_from_filename(Path("stp.dmp.42.gz")), "42")
        self.assertEqual(infer_cycle_from_filename(Path("final.dump")), "single")


if __name__ == "__main__":
    unittest.main()
