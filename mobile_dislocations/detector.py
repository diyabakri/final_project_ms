"""Deterministic mobile dislocation clustering with O(M log M) periodic neighbor search."""

from __future__ import annotations

from collections import deque
from typing import Protocol

import numpy as np
from scipy.spatial import cKDTree

from .models import BoxBounds, MobileDislocationConfig, MobileDislocationResult
from .pbc import apply_minimum_image


class NeighborGraphBuilder(Protocol):
    """Builds a CSR adjacency graph of close, co-moving active atoms."""

    def build_csr(
        self,
        active_positions: np.ndarray,
        active_dirs: np.ndarray,
        box: BoxBounds,
        cutoff: float,
        cos_theta_max: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        ...


class PeriodicKDTreeGraphBuilder:
    """Periodic cKDTree neighbor builder producing deterministic sorted CSR lists."""

    def build_csr(
        self,
        active_positions: np.ndarray,
        active_dirs: np.ndarray,
        box: BoxBounds,
        cutoff: float,
        cos_theta_max: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_active = active_positions.shape[0]
        if n_active < 2:
            return np.zeros(n_active + 1, dtype=np.intp), np.empty(0, dtype=np.intp)

        lengths = box.lengths_array
        wrapped = np.mod(active_positions - box.lows_array, lengths)
        wrapped = np.where(wrapped >= lengths, 0.0, wrapped)

        tree = cKDTree(wrapped, boxsize=lengths)
        pairs = tree.query_pairs(r=cutoff, output_type="ndarray")
        if pairs.shape[0] == 0:
            return np.zeros(n_active + 1, dtype=np.intp), np.empty(0, dtype=np.intp)

        u = pairs[:, 0]
        v = pairs[:, 1]

        # Enforce strict `< cutoff` and `|dot| > cos_theta_max` to match original semantics.
        deltas = apply_minimum_image(active_positions[v] - active_positions[u], lengths)
        dist_sq = np.einsum("ij,ij->i", deltas, deltas)
        dots = np.abs(np.einsum("ij,ij->i", active_dirs[u], active_dirs[v]))
        valid = (dist_sq < cutoff * cutoff) & (dots > cos_theta_max)

        u = u[valid]
        v = v[valid]
        if u.size == 0:
            return np.zeros(n_active + 1, dtype=np.intp), np.empty(0, dtype=np.intp)

        # Symmetrize undirected edges and sort for deterministic BFS traversal.
        src = np.concatenate((u, v))
        dst = np.concatenate((v, u))
        order = np.lexsort((dst, src))
        src = src[order]
        dst = dst[order]
        offsets = np.searchsorted(src, np.arange(n_active + 1))
        return offsets, dst


class MobileDislocationDetector:
    """Identifies groups of nearby atoms moving coherently between two frames."""

    def __init__(
        self,
        config: MobileDislocationConfig | None = None,
        graph_builder: NeighborGraphBuilder | None = None,
    ) -> None:
        self._cfg = config or MobileDislocationConfig()
        self._graph_builder = graph_builder or PeriodicKDTreeGraphBuilder()

    @property
    def config(self) -> MobileDislocationConfig:
        return self._cfg

    def detect(
        self,
        old_positions: np.ndarray,
        new_positions: np.ndarray,
        box: BoxBounds,
    ) -> MobileDislocationResult:
        """Compute displacements and cluster coherently moving atoms."""
        displacements = apply_minimum_image(new_positions - old_positions, box.lengths_array)
        magnitudes = np.linalg.norm(displacements, axis=1)
        group_ids = np.full(magnitudes.shape[0], -10, dtype=np.int64)

        active_indices = np.flatnonzero(
            (magnitudes > self._cfg.r_min) & (magnitudes < self._cfg.r_max)
        )
        if active_indices.size == 0:
            return MobileDislocationResult(
                group_ids=group_ids,
                displacements=displacements,
                magnitudes=magnitudes,
                active_count=0,
                dislocation_count=0,
                atoms_per_dislocation=(),
            )

        active_pos = new_positions[active_indices]
        active_dirs = displacements[active_indices] / magnitudes[active_indices, None]
        offsets, neighbors = self._graph_builder.build_csr(
            active_positions=active_pos,
            active_dirs=active_dirs,
            box=box,
            cutoff=self._cfg.neighbor_cutoff,
            cos_theta_max=self._cfg.cos_theta_max,
        )

        active_groups, atoms_per_group = self._cluster_components(
            active_indices.size, offsets, neighbors
        )
        group_ids[active_indices] = active_groups

        return MobileDislocationResult(
            group_ids=group_ids,
            displacements=displacements,
            magnitudes=magnitudes,
            active_count=int(active_indices.size),
            dislocation_count=len(atoms_per_group),
            atoms_per_dislocation=tuple(atoms_per_group),
        )

    def _cluster_components(
        self,
        n_active: int,
        offsets: np.ndarray,
        neighbors: np.ndarray,
    ) -> tuple[np.ndarray, list[int]]:
        """Deterministic BFS connected components over aligned neighbor CSR graph."""
        active_groups = np.full(n_active, -1, dtype=np.int64)
        next_group_id = 1
        atoms_per_group: list[int] = []

        for seed in range(n_active):
            if active_groups[seed] != -1:
                continue

            members = self._bfs(seed, active_groups, offsets, neighbors)
            if len(members) >= self._cfg.min_atoms:
                active_groups[members] = next_group_id
                atoms_per_group.append(len(members))
                next_group_id += 1

        return active_groups, atoms_per_group

    @staticmethod
    def _bfs(
        seed: int,
        active_groups: np.ndarray,
        offsets: np.ndarray,
        neighbors: np.ndarray,
    ) -> list[int]:
        active_groups[seed] = 0
        queue: deque[int] = deque([seed])
        members = [seed]

        while queue:
            curr = queue.popleft()
            start = int(offsets[curr])
            end = int(offsets[curr + 1])
            for nb in neighbors[start:end]:
                nb_int = int(nb)
                if active_groups[nb_int] == -1:
                    active_groups[nb_int] = 0
                    queue.append(nb_int)
                    members.append(nb_int)

        return members
