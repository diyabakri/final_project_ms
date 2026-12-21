"""Unit tests for periodic box geometry utilities."""

import unittest
import numpy as np

from grain_analysis.geometry import (
    SimulationBox,
    periodic_center_of_mass,
    periodic_distances,
    periodic_max_diameter,
)


class TestGeometry(unittest.TestCase):
    def test_periodic_distances_wraps_across_boundaries(self) -> None:
        box = SimulationBox(10.0, 10.0, 10.0)
        positions = np.array(
            [
                [0.5, 0.0, 0.0],
                [9.5, 0.0, 0.0],
                [5.5, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        target = np.array([0.5, 0.0, 0.0], dtype=np.float64)

        dists = periodic_distances(positions, target, box)

        np.testing.assert_allclose(dists, [0.0, 1.0, 5.0])

    def test_periodic_distances_empty_positions_returns_empty(self) -> None:
        box = SimulationBox(10.0, 10.0, 10.0)
        positions = np.empty((0, 3), dtype=np.float64)
        target = np.array([0.0, 0.0, 0.0], dtype=np.float64)

        dists = periodic_distances(positions, target, box)

        self.assertEqual(dists.shape, (0,))

    def test_periodic_center_of_mass_handles_zero_without_nan(self) -> None:
        coords = np.array([-1.0, 0.0, 1.0], dtype=np.float64)

        com = periodic_center_of_mass(coords, box_length=100.0)

        self.assertFalse(np.isnan(com))
        self.assertAlmostEqual(com, 0.0)

    def test_periodic_center_of_mass_unwraps_split_grain_at_boundary(self) -> None:
        # Grain straddling +/-50 boundary in box of length 100
        coords = np.array([48.0, 49.0, -49.0, -48.0], dtype=np.float64)

        com = periodic_center_of_mass(coords, box_length=100.0)

        # Unwrapped: [48, 49, 51, 52] -> mean 50.0 -> wrapped within [-50, 50]
        self.assertAlmostEqual(abs(com), 50.0, places=5)

    def test_periodic_max_diameter_returns_furthest_pair(self) -> None:
        box = SimulationBox(100.0, 100.0, 100.0)
        positions = np.array(
            [
                [0.0, 0.0, 0.0],
                [3.0, 4.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )

        diameter, p1, p2 = periodic_max_diameter(positions, box)

        self.assertAlmostEqual(diameter, 5.0)
        np.testing.assert_allclose(np.sort([p1[0], p2[0]]), [0.0, 3.0])

    def test_periodic_max_diameter_single_point_returns_zero(self) -> None:
        box = SimulationBox(10.0, 10.0, 10.0)
        positions = np.array([[2.0, 3.0, 4.0]], dtype=np.float64)

        diameter, p1, p2 = periodic_max_diameter(positions, box)

        self.assertEqual(diameter, 0.0)
        np.testing.assert_allclose(p1, [2.0, 3.0, 4.0])
        np.testing.assert_allclose(p2, [2.0, 3.0, 4.0])


if __name__ == "__main__":
    unittest.main()
