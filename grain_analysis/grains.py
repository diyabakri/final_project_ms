"""Grain segmentation and cross-step grain ID tracking."""

from dataclasses import dataclass
import numpy as np

from grain_analysis.config import GrainConfig
from grain_analysis.geometry import (
    SimulationBox,
    periodic_center_of_mass,
    periodic_distances,
)
from grain_analysis.graph import connected_components


@dataclass(frozen=True, slots=True)
class GrainRecord:
    """Summary metrics for a single segmented grain."""

    grain_id: int
    center: np.ndarray
    atom_count: int


@dataclass(slots=True)
class GrainHistory:
    """Tracked grain state persisted across dump steps."""

    grain_ids: np.ndarray
    centers: np.ndarray
    atom_counts: np.ndarray


@dataclass(slots=True)
class GrainSegmentationResult:
    """Output of single-frame grain segmentation."""

    cluster_ids: np.ndarray
    gb_fraction: np.ndarray
    grains: list[GrainRecord]
    box_center: np.ndarray


class GrainSegmenter:
    """Segments crystalline grains from bulk/GB atom neighbor topology."""

    def __init__(self, config: GrainConfig) -> None:
        self._cfg = config

    def segment(
        self,
        positions: np.ndarray,
        c_cnt: np.ndarray,
        neighbor_pairs: np.ndarray,
        box: SimulationBox,
    ) -> GrainSegmentationResult:
        n_atoms = positions.shape[0]
        is_gb = c_cnt > self._cfg.bulk_cnt_max
        gb_fraction = self._compute_gb_fraction(n_atoms, is_gb, neighbor_pairs)

        core_mask = (~is_gb) & (gb_fraction < self._cfg.core_gb_fraction)
        shell_mask = (
            (~is_gb)
            & (gb_fraction >= self._cfg.core_gb_fraction)
            & (gb_fraction < self._cfg.shell_gb_fraction)
        )

        raw_labels = self._label_core_and_shell(
            n_atoms, core_mask, shell_mask, neighbor_pairs
        )
        cluster_ids, grains = self._filter_and_summarize(
            raw_labels, positions, box
        )
        box_center = positions.mean(axis=0) if n_atoms > 0 else np.zeros(3)

        return GrainSegmentationResult(
            cluster_ids=cluster_ids,
            gb_fraction=gb_fraction,
            grains=grains,
            box_center=box_center,
        )

    @staticmethod
    def _compute_gb_fraction(
        n_atoms: int,
        is_gb: np.ndarray,
        neighbor_pairs: np.ndarray,
    ) -> np.ndarray:
        if neighbor_pairs.size == 0:
            return is_gb.astype(np.float64)
        u = neighbor_pairs[:, 0]
        v = neighbor_pairs[:, 1]
        n_tot = np.bincount(u, minlength=n_atoms) + 1
        n_gb = np.bincount(u, weights=is_gb[v], minlength=n_atoms) + is_gb
        return n_gb / n_tot

    @staticmethod
    def _label_core_and_shell(
        n_atoms: int,
        core_mask: np.ndarray,
        shell_mask: np.ndarray,
        neighbor_pairs: np.ndarray,
    ) -> np.ndarray:
        labels = np.full(n_atoms, -1, dtype=np.intp)
        core_indices = np.flatnonzero(core_mask)
        if core_indices.size == 0:
            return labels

        # Map global atom indices to compact core indices [0 .. n_core - 1]
        core_map = np.full(n_atoms, -1, dtype=np.intp)
        core_map[core_indices] = np.arange(core_indices.size, dtype=np.intp)

        if neighbor_pairs.size > 0:
            u = neighbor_pairs[:, 0]
            v = neighbor_pairs[:, 1]
            cc_mask = (u < v) & core_mask[u] & core_mask[v]
            core_comp = connected_components(
                core_indices.size,
                core_map[u[cc_mask]],
                core_map[v[cc_mask]],
            )
            labels[core_indices] = core_indices[core_comp]

            # Attach shell atoms to earliest-seed adjacent core component
            cs_mask = core_mask[u] & shell_mask[v]
            if np.any(cs_mask):
                shell_targets = v[cs_mask]
                src_labels = labels[u[cs_mask]]
                shell_best = np.full(n_atoms, n_atoms, dtype=np.intp)
                np.minimum.at(shell_best, shell_targets, src_labels)
                assigned = shell_best < n_atoms
                labels[assigned] = shell_best[assigned]
        else:
            labels[core_indices] = core_indices

        return labels

    def _filter_and_summarize(
        self,
        raw_labels: np.ndarray,
        positions: np.ndarray,
        box: SimulationBox,
    ) -> tuple[np.ndarray, list[GrainRecord]]:
        cluster_ids = np.full(raw_labels.shape[0], -1, dtype=np.int64)
        valid_mask = raw_labels >= 0
        if not np.any(valid_mask):
            return cluster_ids, []

        valid_atoms = np.flatnonzero(valid_mask)
        valid_labels = raw_labels[valid_atoms]
        order = np.argsort(valid_labels, kind="mergesort")
        sorted_atoms = valid_atoms[order]
        sorted_labels = valid_labels[order]

        unique_labels, start_idx, counts = np.unique(
            sorted_labels, return_index=True, return_counts=True
        )

        grains: list[GrainRecord] = []
        next_id = self._cfg.first_grain_id
        for start, count in zip(start_idx, counts):
            if count <= self._cfg.min_atoms:
                continue
            atom_idx = sorted_atoms[start : start + count]
            cluster_ids[atom_idx] = next_id
            gx = periodic_center_of_mass(positions[atom_idx, 0], box.lx)
            gy = periodic_center_of_mass(positions[atom_idx, 1], box.ly)
            gz = periodic_center_of_mass(positions[atom_idx, 2], box.lz)
            grains.append(
                GrainRecord(
                    grain_id=next_id,
                    center=np.array([gx, gy, gz], dtype=np.float64),
                    atom_count=int(count),
                )
            )
            next_id += 1

        return cluster_ids, grains


class GrainTracker:
    """Matches segmented grains against previous-step grain history."""

    def __init__(self, config: GrainConfig) -> None:
        self._cfg = config

    def match(
        self,
        centers: np.ndarray,
        atom_counts: np.ndarray,
        history: GrainHistory | None,
        box: SimulationBox,
    ) -> tuple[np.ndarray, GrainHistory]:
        n_new = centers.shape[0]
        if history is None or history.grain_ids.size == 0:
            ids = np.arange(
                self._cfg.first_grain_id,
                self._cfg.first_grain_id + n_new,
                dtype=np.int64,
            )
            return ids, GrainHistory(ids.copy(), centers.copy(), atom_counts.copy())

        assigned = np.empty(n_new, dtype=np.int64)
        next_new_id = max(
            int(history.grain_ids.max()) + 1,
            history.grain_ids.size + self._cfg.first_grain_id,
        )

        for idx in range(n_new):
            dists = periodic_distances(history.centers, centers[idx], box)
            best = int(np.argmin(dists))
            size_diff = abs(int(history.atom_counts[best]) - int(atom_counts[idx]))
            within_shift = dists[best] < self._cfg.max_shift
            within_size = size_diff < self._cfg.size_tolerance * history.atom_counts[best]
            if within_shift and within_size:
                assigned[idx] = history.grain_ids[best]
            else:
                assigned[idx] = next_new_id
                next_new_id += 1

        updated = self._merge_history(assigned, centers, atom_counts, history)
        return assigned, updated

    @staticmethod
    def _merge_history(
        new_ids: np.ndarray,
        new_centers: np.ndarray,
        new_counts: np.ndarray,
        old: GrainHistory,
    ) -> GrainHistory:
        all_ids = np.concatenate([new_ids, old.grain_ids])
        all_centers = np.vstack([new_centers, old.centers]) if new_centers.size else old.centers
        all_counts = np.concatenate([new_counts, old.atom_counts])

        _, first_idx = np.unique(all_ids, return_index=True)
        keep = np.sort(first_idx)
        return GrainHistory(
            grain_ids=all_ids[keep],
            centers=all_centers[keep],
            atom_counts=all_counts[keep],
        )
