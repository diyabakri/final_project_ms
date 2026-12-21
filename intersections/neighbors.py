"""High-performance spatial neighbor search using SciPy cKDTree (with triclinic fallback).

Implements a Strategy pattern (NeighborFinder protocol) so orthorhombic boxes
use C++ periodic cKDTree while triclinic boxes use a vectorized cell-list.
"""

from __future__ import annotations

from typing import Protocol
import numpy as np
from scipy.spatial import cKDTree

from . import frame as fr
from . import frame_com as fc

# ---------------------------------------------------------------------------
# Module-level state (API-compatible with src_python.neighbors)
# ---------------------------------------------------------------------------
mycell: np.ndarray | None = None
cell: np.ndarray | None = None
ncell: np.ndarray | None = None
neicells: np.ndarray | None = None

neilist: np.ndarray | None = None
neilist_r: np.ndarray | None = None      # Cached distances matching neilist!
neilist_count: np.ndarray | None = None  # Exact valid neighbor count per atom
neilist1st: np.ndarray | None = None
neilistp: np.ndarray | None = None

max_ncell: np.ndarray = np.zeros(3, dtype=np.int32)
min_ncell: np.ndarray = np.zeros(3, dtype=np.int32)
cell_size: int = 0
cell_sizep: int = 0
max_neicells: int = 27
maxincell: int = 180
cellcoo: np.ndarray = np.zeros(3, dtype=np.int32)
rcell: float = 0.0

_finder: NeighborFinder | None = None


class NeighborFinder(Protocol):
    """Abstraction for spatial neighbor queries (Dependency Inversion)."""

    def query_one(self, atom_idx: int, n_nei: int, cutoff: float) -> tuple[int, np.ndarray, np.ndarray]:
        ...

    def query_all(self, n_nei: int, cutoff: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ...


class PeriodicKDTreeFinder:
    """C++ cKDTree neighbor finder for orthorhombic boxes (full or partial PBC)."""

    def __init__(self, positions: np.ndarray, cornerl: np.ndarray, box: np.ndarray, pbc: np.ndarray) -> None:
        self._natoms = positions.shape[0]
        coords = (positions - cornerl).astype(np.float64, copy=True)
        boxsize = np.zeros(3, dtype=np.float64)
        for dim in range(3):
            if pbc[dim]:
                length = float(box[dim])
                # cKDTree requires 0 <= coord < boxsize[dim]
                coords[:, dim] = np.mod(coords[:, dim], length)
                # Guard against float rounding landing exactly on length
                coords[coords[:, dim] >= length, dim] = 0.0
                boxsize[dim] = length
        self._coords = coords
        self._tree = cKDTree(coords, boxsize=boxsize if np.any(pbc) else None)

    def query_one(self, atom_idx: int, n_nei: int, cutoff: float) -> tuple[int, np.ndarray, np.ndarray]:
        k_query = min(n_nei + 1, self._natoms)
        dists, idxs = self._tree.query(
            self._coords[atom_idx],
            k=k_query,
            distance_upper_bound=float(cutoff),
        )
        dists = np.atleast_1d(dists)
        idxs = np.atleast_1d(idxs)

        valid = (idxs < self._natoms) & (idxs != atom_idx) & (dists < cutoff)
        v_idx = idxs[valid][:n_nei]
        v_dst = dists[valid][:n_nei]

        found_i = np.zeros(n_nei, dtype=np.int32)
        found_r = np.zeros(n_nei, dtype=np.float32)
        n_found = int(v_idx.size)
        if n_found:
            found_i[:n_found] = v_idx.astype(np.int32)
            found_r[:n_found] = v_dst.astype(np.float32)
        return n_found, found_i, found_r

    def query_all(self, n_nei: int, cutoff: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k_query = min(n_nei + 1, self._natoms)
        # workers=-1 uses all CPU cores in C++ with GIL released
        dists, idxs = self._tree.query(
            self._coords,
            k=k_query,
            distance_upper_bound=float(cutoff),
            workers=-1,
        )
        if k_query == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]

        # Column 0 is self (distance 0); handle degenerate zero-distance ties safely
        atom_ids = np.arange(self._natoms)[:, None]
        is_self = idxs == atom_ids
        # Mask out self and out-of-range sentinel (natoms)
        valid = (~is_self) & (idxs < self._natoms) & (dists < cutoff)

        out_i = np.zeros((self._natoms, n_nei), dtype=np.int32)
        out_r = np.full((self._natoms, n_nei), np.inf, dtype=np.float32)

        # Fast path: column 0 is self for every atom (true when no duplicate coordinates)
        if np.all(is_self[:, 0]):
            sub_i = idxs[:, 1: n_nei + 1]
            sub_r = dists[:, 1: n_nei + 1]
            sub_v = valid[:, 1: n_nei + 1]
            cols = sub_i.shape[1]
            out_i[:, :cols] = np.where(sub_v, sub_i, 0).astype(np.int32)
            out_r[:, :cols] = np.where(sub_v, sub_r, np.inf).astype(np.float32)
            counts = sub_v.sum(axis=1).astype(np.int32)
            return out_i, out_r, counts

        # Fallback if any atoms share exact coordinates
        counts = np.zeros(self._natoms, dtype=np.int32)
        for i in range(self._natoms):
            mask = valid[i]
            vi = idxs[i, mask][:n_nei]
            vr = dists[i, mask][:n_nei]
            c = vi.size
            counts[i] = c
            if c:
                out_i[i, :c] = vi
                out_r[i, :c] = vr
        return out_i, out_r, counts


class TriclinicCellListFinder:
    """Vectorized cell-list neighbor finder for tilted (triclinic) boxes."""

    def __init__(self, cutoff: float) -> None:
        self._cutoff = float(cutoff)
        n_cells = np.maximum(1, (fr.lbase / self._cutoff).astype(np.int32))
        self._dims = n_cells + 1
        proj = fr.v_proj(fr.xp - fr.cornerl)
        cco = np.clip((proj / self._cutoff).astype(np.int32), 0, n_cells)
        self._flat = cco[:, 0] + self._dims[0] * (cco[:, 1] + self._dims[1] * cco[:, 2])

        order = np.argsort(self._flat, kind="mergesort")
        self._sorted_atoms = order.astype(np.int32)
        total_cells = int(np.prod(self._dims))
        counts = np.bincount(self._flat, minlength=total_cells)
        self._starts = np.zeros(total_cells + 1, dtype=np.int32)
        np.cumsum(counts, out=self._starts[1:])

        # Precompute 27 neighbor cell offsets
        nx, ny, nz = int(self._dims[0]), int(self._dims[1]), int(self._dims[2])
        ci, cj, ck = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
        ci = ci.ravel()
        cj = cj.ravel()
        ck = ck.ravel()
        cidx = ci + nx * (cj + ny * ck)
        self._neicells = np.empty((total_cells, 27), dtype=np.int32)
        slot = 0
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for dk in (-1, 0, 1):
                    ni = (ci + di) % nx
                    nj = (cj + dj) % ny
                    nk = (ck + dk) % nz
                    self._neicells[cidx, slot] = ni + nx * (nj + ny * nk)
                    slot += 1

    def query_one(self, atom_idx: int, n_nei: int, cutoff: float) -> tuple[int, np.ndarray, np.ndarray]:
        ncells = np.unique(self._neicells[self._flat[atom_idx]])
        chunks = [self._sorted_atoms[self._starts[c]: self._starts[c + 1]] for c in ncells]
        cand = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int32)
        cand = cand[cand != atom_idx]
        if cand.size == 0:
            return 0, np.zeros(n_nei, dtype=np.int32), np.zeros(n_nei, dtype=np.float32)

        diff = fr.v_minus(fr.xp[atom_idx], fr.xp[cand])
        dists = np.linalg.norm(diff, axis=1)
        mask = dists < cutoff
        cand = cand[mask]
        dists = dists[mask]
        if cand.size > 1:
            order = np.argsort(dists)
            cand = cand[order]
            dists = dists[order]

        n_found = min(int(cand.size), n_nei)
        found_i = np.zeros(n_nei, dtype=np.int32)
        found_r = np.zeros(n_nei, dtype=np.float32)
        if n_found:
            found_i[:n_found] = cand[:n_found]
            found_r[:n_found] = dists[:n_found]
        return n_found, found_i, found_r

    def query_all(self, n_nei: int, cutoff: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        out_i = np.zeros((fr.natoms, n_nei), dtype=np.int32)
        out_r = np.full((fr.natoms, n_nei), np.inf, dtype=np.float32)
        counts = np.zeros(fr.natoms, dtype=np.int32)
        for i in range(fr.natoms):
            nf, fi, fr_d = self.query_one(i, n_nei, cutoff)
            counts[i] = nf
            if nf:
                out_i[i, :nf] = fi[:nf]
                out_r[i, :nf] = fr_d[:nf]
        return out_i, out_r, counts


# ---------------------------------------------------------------------------
# Public API (mirrors src_python.neighbors)
# ---------------------------------------------------------------------------

def fill_cells() -> None:
    """Build spatial index for the current frame."""
    global _finder, max_ncell, cell_size, cell_sizep

    if rcell <= 0.0:
        raise ValueError(f"rcell must be positive, got {rcell}")

    cell_sizep = cell_size
    if not fr.tilted:
        max_ncell[:] = np.maximum(1, (fr.box / rcell).astype(np.int32))
        _finder = PeriodicKDTreeFinder(fr.xp, fr.cornerl, fr.box, fr.pbc)
    else:
        max_ncell[:] = np.maximum(1, (fr.lbase / rcell).astype(np.int32))
        _finder = TriclinicCellListFinder(rcell)

    cell_size = int((max_ncell[0] + 1) * (max_ncell[1] + 1) * (max_ncell[2] + 1))


def fill_neilist() -> None:
    """Populate neilist, neilist_r, and neilist_count for all atoms in bulk."""
    global neilist, neilist_r, neilist_count
    if _finder is None:
        fill_cells()
    neilist, neilist_r, neilist_count = _finder.query_all(fc.max_n_nei, rcell)


def get_nneis(seek_my: int, n_nei: int) -> tuple[int, np.ndarray, np.ndarray]:
    """Find up to n_nei nearest neighbors of atom seek_my within rcell."""
    if _finder is None:
        fill_cells()
    return _finder.query_one(seek_my, n_nei, rcell)


def get_nneis_p(seek_my: int, n_nei: int) -> tuple[int, np.ndarray, np.ndarray]:
    """Fast lookup of up to n_nei nearest neighbors from prebuilt neilist."""
    found_i = np.zeros(n_nei, dtype=np.int32)
    found_r = np.zeros(n_nei, dtype=np.float32)

    if neilist is None or neilist_count is None or n_nei > fc.max_n_nei:
        return 0, found_i, found_r

    n_found = min(int(neilist_count[seek_my]), n_nei)
    if n_found > 0:
        found_i[:n_found] = neilist[seek_my, :n_found]
        if neilist_r is not None:
            found_r[:n_found] = neilist_r[seek_my, :n_found]
        else:
            diff = fr.v_minus(fr.xp[seek_my], fr.xp[found_i[:n_found]])
            found_r[:n_found] = np.linalg.norm(diff, axis=1).astype(np.float32)
    return n_found, found_i, found_r


def keep_nlist(keep_1st: bool, keep_p: bool) -> None:
    """Save snapshots of neilist."""
    global neilist1st, neilistp
    if keep_1st:
        neilist1st = neilist.copy()
    if keep_p:
        neilistp = neilist.copy()
