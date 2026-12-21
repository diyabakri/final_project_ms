"""Vectorized split-interstitial position optimizer."""

from __future__ import annotations

import numpy as np

from . import frame as fr
from . import global_ as glb
from . import neighbors as nei
from .v3d import v_len


def minimal_distances(
    acc: float,
    id_atom: int,
    nreq_addi: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find optimal split-interstitial pair (xyz_new, xyz_pre, xyz_pre - xyz_new).

    Evaluates the full x grid in one vectorized NumPy pass instead of nested Python loops.
    """
    n_found, found_nei_i, found_nei_r = nei.get_nneis(id_atom, nreq_addi)
    if n_found == 0:
        raise RuntimeError(f"minimal_distances: atom {id_atom} has no neighbors")

    original = fr.xp[id_atom].astype(np.float32, copy=True)
    farthest = fr.xp[found_nei_i[n_found - 1]]
    direction = fr.v_minus(original, farthest)
    direction = (direction / np.float32(v_len(direction))).astype(np.float32)

    nndistance = float(found_nei_r[0])
    # Exact grid matching `x = 0.05; while x < 1.1: x += acc`
    n_steps = int(np.ceil((1.1 - 0.05) / acc))
    x_grid = (0.05 + np.arange(n_steps, dtype=np.float64) * acc)
    x_grid = x_grid[x_grid < 1.1]

    offsets = (x_grid[:, None] * nndistance * direction[None, :]).astype(np.float32)
    v1_all = fr.v_minus(original[None, :], offsets)      # (S, 3)
    v2_all = fr.v_minus(original[None, :], -offsets)     # (S, 3)

    nei_pos = fr.xp[found_nei_i[:n_found]]               # (N, 3)
    # Broadcast (S, 1, 3) - (1, N, 3) -> (S, N, 3)
    d1 = np.linalg.norm(fr.v_minus(v1_all[:, None, :], nei_pos[None, :, :]), axis=2).astype(np.float64)
    d2 = np.linalg.norm(fr.v_minus(v2_all[:, None, :], nei_pos[None, :, :]), axis=2).astype(np.float64)

    power = float(glb.power)
    with np.errstate(divide="ignore"):
        y = np.sum(np.power(d1, -power) + np.power(d2, -power), axis=1)
        y += np.power(2.0 * x_grid * nndistance, -power)

    best_idx = int(np.argmin(y))
    xyz_new = v1_all[best_idx].copy()
    xyz_pre = v2_all[best_idx].copy()
    if glb.debugmode:
        print(f"n_found = {n_found}, x1 = {x_grid[best_idx]:.6f}")
    return xyz_new, xyz_pre, (xyz_pre - xyz_new).astype(np.float32)
