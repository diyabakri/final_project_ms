"""Vectorized graph algorithms using NumPy."""

import numpy as np


def connected_components(
    n_nodes: int,
    u: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    """Find connected components via vectorized Shiloach-Vishkin pointer jumping.

    Returns an array of shape (n_nodes,) where each node holds the minimum
    node index in its connected component.
    """
    parent = np.arange(n_nodes, dtype=np.intp)
    if n_nodes == 0 or u.size == 0:
        return parent

    while True:
        pu = parent[u]
        pv = parent[v]
        mask = pu != pv
        if not np.any(mask):
            break
        um = pu[mask]
        vm = pv[mask]
        high = np.maximum(um, vm)
        low = np.minimum(um, vm)
        parent[high] = low

        # Pointer jumping to compress trees to depth 1
        while True:
            grandparent = parent[parent]
            if np.array_equal(grandparent, parent):
                break
            parent = grandparent

    return parent
