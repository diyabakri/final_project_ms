"""Unit tests for dislocation clustering and cumulative tracking."""

import unittest
import numpy as np

from grain_analysis.config import DislocationConfig
from grain_analysis.geometry import SimulationBox
from grain_analysis.dislocations import DislocationAnalyzer, DislocationState


class TestDislocations(unittest.TestCase):
    def test_clusters_aligned_displaced_neighbors_and_tracks_cumulative_counts(self) -> None:
        # 5 displaced atoms aligned along +x, 1 stationary atom
        pids = np.array([10, 20, 30, 40, 50, 60], dtype=np.int64)
        positions = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [50.0, 50.0, 50.0],
            ],
            dtype=np.float64,
        )
        displacements = np.array(
            [
                [2.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.1, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        c_cnt = np.array([4, 4, 4, 4, 4, 3], dtype=np.float64)
        # Neighbor pairs within cutoff 3.0 among atoms 0..4
        pairs = np.array(
            [[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2], [3, 4], [4, 3]],
            dtype=np.intp,
        )
        box = SimulationBox(100.0, 100.0, 100.0)
        analyzer = DislocationAnalyzer(DislocationConfig(min_atoms=4))

        res1 = analyzer.analyze(pids, positions, displacements, c_cnt, pairs, box, state=None)

        self.assertEqual(len(res1.clusters), 1)
        self.assertEqual(res1.clusters[0].atom_count, 5)
        self.assertAlmostEqual(res1.clusters[0].length, 4.0)
        np.testing.assert_array_equal(res1.group_ids[:5], [1, 1, 1, 1, 1])
        self.assertEqual(res1.group_ids[5], -10)
        np.testing.assert_array_equal(res1.cumulative_counts[:5], [1, 1, 1, 1, 1])

        # Step 2 with permuted particle IDs verifies O(N log N) PID alignment
        perm = np.array([5, 4, 3, 2, 1, 0])
        perm_pairs = np.array(
            [[1, 2], [2, 1], [2, 3], [3, 2], [3, 4], [4, 3], [4, 5], [5, 4]],
            dtype=np.intp,
        )
        res2 = analyzer.analyze(
            pids[perm],
            positions[perm],
            displacements[perm],
            c_cnt[perm],
            perm_pairs,
            box,
            state=res1.state,
        )
        self.assertEqual(res2.cumulative_counts[0], 0)  # pid 60
        np.testing.assert_array_equal(res2.cumulative_counts[1:], [2, 2, 2, 2, 2])


if __name__ == "__main__":
    unittest.main()
