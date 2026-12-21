"""Dislocation clustering and O(N log N) cumulative dislocation tracking."""

from collections import deque
from dataclasses import dataclass
import numpy as np

from grain_analysis.config import DislocationConfig
from grain_analysis.geometry import SimulationBox, periodic_max_diameter


@dataclass(frozen=True, slots=True)
class DislocationCluster:
    """Summary metrics for a single detected dislocation cluster."""

    cluster_id: int
    atom_count: int
    center: np.ndarray
    length: float
    mean_cnt: float
    max_displacement: float
    mean_displacement: float
    max_direction: np.ndarray
    endpoint_top: np.ndarray
    endpoint_bottom: np.ndarray


@dataclass(slots=True)
class DislocationState:
    """Cumulative dislocation counts aligned by particle ID."""

    particle_ids: np.ndarray
    cumulative_counts: np.ndarray


@dataclass(slots=True)
class DislocationResult:
    """Single-frame dislocation analysis output."""

    group_ids: np.ndarray
    cumulative_counts: np.ndarray
    clusters: list[DislocationCluster]
    state: DislocationState


class DislocationAnalyzer:
    """Detects aligned displaced-atom clusters and tracks cumulative counts."""

    def __init__(self, config: DislocationConfig) -> None:
        self._cfg = config

    def analyze(
        self,
        particle_ids: np.ndarray,
        positions: np.ndarray,
        displacements: np.ndarray,
        c_cnt: np.ndarray,
        neighbor_pairs: np.ndarray,
        box: SimulationBox,
        state: DislocationState | None = None,
    ) -> DislocationResult:
        n_atoms = particle_ids.shape[0]
        cumulative = self._align_previous_counts(particle_ids, state)
        group_ids = np.full(n_atoms, -10, dtype=np.int64)

        mags = np.linalg.norm(displacements, axis=1)
        active_indices = np.flatnonzero(mags > self._cfg.min_displacement)
        if active_indices.size == 0:
            next_state = DislocationState(particle_ids.copy(), cumulative.copy())
            return DislocationResult(group_ids, cumulative, [], next_state)

        clusters = self._cluster_displaced_atoms(
            n_atoms=n_atoms,
            active_indices=active_indices,
            positions=positions,
            displacements=displacements,
            mags=mags,
            c_cnt=c_cnt,
            neighbor_pairs=neighbor_pairs,
            box=box,
            group_ids=group_ids,
            cumulative=cumulative,
        )
        next_state = DislocationState(particle_ids.copy(), cumulative.copy())
        return DislocationResult(group_ids, cumulative, clusters, next_state)

    @staticmethod
    def _align_previous_counts(
        particle_ids: np.ndarray,
        state: DislocationState | None,
    ) -> np.ndarray:
        """Align previous-step counts to current particle order in O(N log N)."""
        n_atoms = particle_ids.shape[0]
        if state is None or state.particle_ids.size == 0:
            return np.zeros(n_atoms, dtype=np.int64)

        order = np.argsort(state.particle_ids)
        sorted_old_pids = state.particle_ids[order]
        sorted_old_counts = state.cumulative_counts[order]

        pos = np.searchsorted(sorted_old_pids, particle_ids)
        in_bounds = pos < sorted_old_pids.size
        matched = np.zeros(n_atoms, dtype=bool)
        matched[in_bounds] = sorted_old_pids[pos[in_bounds]] == particle_ids[in_bounds]

        aligned = np.zeros(n_atoms, dtype=np.int64)
        aligned[matched] = sorted_old_counts[pos[matched]]
        return aligned

    def _cluster_displaced_atoms(
        self,
        n_atoms: int,
        active_indices: np.ndarray,
        positions: np.ndarray,
        displacements: np.ndarray,
        mags: np.ndarray,
        c_cnt: np.ndarray,
        neighbor_pairs: np.ndarray,
        box: SimulationBox,
        group_ids: np.ndarray,
        cumulative: np.ndarray,
    ) -> list[DislocationCluster]:
        n_active = active_indices.size
        active_mags = mags[active_indices]
        active_dirs = displacements[active_indices] / active_mags[:, None]

        offsets, neighbors = self._build_aligned_csr(
            n_atoms, active_indices, active_dirs, neighbor_pairs
        )

        visited = np.zeros(n_active, dtype=bool)
        clusters: list[DislocationCluster] = []
        next_cluster_id = 1

        for seed in range(n_active):
            if visited[seed]:
                continue
            member_local = self._bfs_cluster(
                seed, visited, offsets, neighbors, active_mags
            )
            member_global = active_indices[member_local]
            if member_global.size <= self._cfg.min_atoms:
                group_ids[member_global] = 0
                continue

            group_ids[member_global] = next_cluster_id
            cumulative[member_global] += 1
            clusters.append(
                self._summarize_cluster(
                    next_cluster_id,
                    member_global,
                    member_local,
                    positions,
                    active_mags,
                    active_dirs,
                    c_cnt,
                    box,
                )
            )
            next_cluster_id += 1

        return clusters

    def _build_aligned_csr(
        self,
        n_atoms: int,
        active_indices: np.ndarray,
        active_dirs: np.ndarray,
        neighbor_pairs: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_active = active_indices.size
        if neighbor_pairs.size == 0:
            return np.zeros(n_active + 1, dtype=np.intp), np.empty(0, dtype=np.intp)

        global_to_local = np.full(n_atoms, -1, dtype=np.intp)
        global_to_local[active_indices] = np.arange(n_active, dtype=np.intp)

        lu = global_to_local[neighbor_pairs[:, 0]]
        lv = global_to_local[neighbor_pairs[:, 1]]
        both_active = (lu >= 0) & (lv >= 0)
        if not np.any(both_active):
            return np.zeros(n_active + 1, dtype=np.intp), np.empty(0, dtype=np.intp)

        lu = lu[both_active]
        lv = lv[both_active]
        dots = np.abs(np.einsum("ij,ij->i", active_dirs[lu], active_dirs[lv]))
        aligned = dots > self._cfg.direction_alignment
        lu = lu[aligned]
        lv = lv[aligned]

        order = np.argsort(lu, kind="mergesort")
        lu = lu[order]
        lv = lv[order]
        offsets = np.searchsorted(lu, np.arange(n_active + 1))
        return offsets, lv

    def _bfs_cluster(
        self,
        seed: int,
        visited: np.ndarray,
        offsets: np.ndarray,
        neighbors: np.ndarray,
        active_mags: np.ndarray,
    ) -> np.ndarray:
        visited[seed] = True
        queue: deque[int] = deque([seed])
        members = [seed]
        running_sum = float(active_mags[seed])
        del_max = self._cfg.max_delta_displacement

        while queue:
            curr = queue.popleft()
            mean_mag = running_sum / len(members)
            start = int(offsets[curr])
            end = int(offsets[curr + 1])
            for nb in neighbors[start:end]:
                nb_int = int(nb)
                if visited[nb_int]:
                    continue
                if abs(float(active_mags[nb_int]) - mean_mag) < del_max:
                    visited[nb_int] = True
                    queue.append(nb_int)
                    members.append(nb_int)
                    running_sum += float(active_mags[nb_int])

        return np.array(members, dtype=np.intp)

    @staticmethod
    def _summarize_cluster(
        cluster_id: int,
        member_global: np.ndarray,
        member_local: np.ndarray,
        positions: np.ndarray,
        active_mags: np.ndarray,
        active_dirs: np.ndarray,
        c_cnt: np.ndarray,
        box: SimulationBox,
    ) -> DislocationCluster:
        pos = positions[member_global]
        mags = active_mags[member_local]
        max_pos = int(np.argmax(mags))
        length, top, bottom = periodic_max_diameter(pos, box)

        return DislocationCluster(
            cluster_id=cluster_id,
            atom_count=int(member_global.size),
            center=pos.mean(axis=0),
            length=length,
            mean_cnt=float(c_cnt[member_global].mean()),
            max_displacement=float(mags[max_pos]),
            mean_displacement=float(mags.mean()),
            max_direction=active_dirs[member_local[max_pos]].copy(),
            endpoint_top=top,
            endpoint_bottom=bottom,
        )
