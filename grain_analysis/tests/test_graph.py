"""Unit tests for vectorized connected components."""

import unittest
import numpy as np

from grain_analysis.graph import connected_components


class TestConnectedComponents(unittest.TestCase):
    def test_two_disconnected_components_and_isolated_node(self) -> None:
        # Nodes 0-1-2, 3-4, isolated 5
        u = np.array([0, 1, 1, 2, 3, 4], dtype=np.intp)
        v = np.array([1, 0, 2, 1, 4, 3], dtype=np.intp)

        labels = connected_components(6, u, v)

        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[1], labels[2])
        self.assertEqual(labels[3], labels[4])
        self.assertNotEqual(labels[0], labels[3])
        self.assertNotEqual(labels[0], labels[5])
        self.assertNotEqual(labels[3], labels[5])

    def test_empty_edges_gives_unique_labels(self) -> None:
        u = np.empty(0, dtype=np.intp)
        v = np.empty(0, dtype=np.intp)

        labels = connected_components(4, u, v)

        self.assertEqual(len(np.unique(labels)), 4)

    def test_chain_graph_merges_into_single_component(self) -> None:
        n = 500
        u = np.arange(n - 1, dtype=np.intp)
        v = np.arange(1, n, dtype=np.intp)

        labels = connected_components(n, np.concatenate([u, v]), np.concatenate([v, u]))

        self.assertEqual(len(np.unique(labels)), 1)


if __name__ == "__main__":
    unittest.main()
