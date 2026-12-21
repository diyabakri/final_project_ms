"""Unit tests for grain boundary & triple junction topology."""

import unittest
import numpy as np

from grain_analysis.boundaries import BoundaryTopologyAnalyzer
from grain_analysis.config import BoundaryConfig


class TestBoundaries(unittest.TestCase):
    def test_detects_gb_and_triple_junction_atoms(self) -> None:
        # Atoms 0,1,2 are surface atoms of grains 2, 3, 4.
        # Atom 3 is GB between grains 2 & 3; atom 4 is TJ between grains 2, 3, 4.
        atom_grain_ids = np.array([2, 3, 4, -1, -1], dtype=np.int64)
        gb_fractions = np.array([0.5, 0.5, 0.5, 1.0, 1.0], dtype=np.float64)
        # Surface -> GB neighbor pairs
        pairs = np.array(
            [
                [0, 3],
                [1, 3],
                [0, 4],
                [1, 4],
                [2, 4],
            ],
            dtype=np.intp,
        )
        analyzer = BoundaryTopologyAnalyzer(BoundaryConfig(surface_gb_fraction=0.2))

        topo = analyzer.analyze(
            atom_grain_ids=atom_grain_ids,
            gb_fractions=gb_fractions,
            surface_neighbor_pairs=pairs,
            max_original_grain_id=4,
            tracked_gb_signatures=None,
            tracked_tj_signatures=None,
        )

        np.testing.assert_array_equal(topo.gban, [0.0, 0.0, 0.0, 2.0, 3.0])
        self.assertEqual(topo.gb_signatures.shape[0], 1)
        self.assertEqual(topo.tj_signatures.shape[0], 1)


if __name__ == "__main__":
    unittest.main()
