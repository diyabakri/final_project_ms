"""Unit tests for grain segmentation and cross-step tracking."""

import unittest
import numpy as np

from grain_analysis.config import GrainConfig
from grain_analysis.geometry import SimulationBox
from grain_analysis.grains import GrainHistory, GrainSegmenter, GrainTracker


class TestGrains(unittest.TestCase):
    def test_segmenter_finds_two_grains_and_marks_gb_minus_one(self) -> None:
        # 4 core atoms in grain A (0..3), 1 GB atom (4), 4 core atoms in grain B (5..8)
        n = 9
        c_cnt = np.array([3, 3, 3, 3, 5, 3, 3, 3, 3], dtype=np.float64)
        positions = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [10.0, 0.0, 0.0],
                [20.0, 0.0, 0.0],
                [21.0, 0.0, 0.0],
                [20.0, 1.0, 0.0],
                [21.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        # Fully connect 0..3 and 5..8
        edges = []
        for grp in ([0, 1, 2, 3], [5, 6, 7, 8]):
            for a in grp:
                for b in grp:
                    if a != b:
                        edges.append((a, b))
        pairs = np.array(edges, dtype=np.intp)
        box = SimulationBox(100.0, 100.0, 100.0)
        cfg = GrainConfig(min_atoms=2)

        seg = GrainSegmenter(cfg).segment(positions, c_cnt, pairs, box)

        self.assertEqual(len(seg.grains), 2)
        self.assertEqual(seg.cluster_ids[4], -1)
        self.assertGreaterEqual(seg.cluster_ids[0], 2)
        self.assertNotEqual(seg.cluster_ids[0], seg.cluster_ids[5])
        self.assertEqual(sorted(g.atom_count for g in seg.grains), [4, 4])

    def test_tracker_preserves_grain_id_across_steps_when_within_tolerance(self) -> None:
        box = SimulationBox(100.0, 100.0, 100.0)
        cfg = GrainConfig(max_shift=6.0, size_tolerance=0.2, min_atoms=2)
        tracker = GrainTracker(cfg)

        history = GrainHistory(
            grain_ids=np.array([2, 3], dtype=np.int64),
            centers=np.array([[10.0, 0.0, 0.0], [50.0, 0.0, 0.0]], dtype=np.float64),
            atom_counts=np.array([1000, 2000], dtype=np.int64),
        )
        # Step 2: grain near [11, 0, 0] matches ID 2; new grain at [80, 0, 0] gets new ID
        new_centers = np.array([[11.0, 0.0, 0.0], [80.0, 0.0, 0.0]], dtype=np.float64)
        new_counts = np.array([1050, 1500], dtype=np.int64)

        assigned_ids, updated_history = tracker.match(
            new_centers, new_counts, history, box
        )

        self.assertEqual(assigned_ids[0], 2)
        self.assertGreater(assigned_ids[1], 3)
        self.assertEqual(len(updated_history.grain_ids), 3)


if __name__ == "__main__":
    unittest.main()
