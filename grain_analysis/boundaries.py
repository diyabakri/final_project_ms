"""Grain boundary and triple junction topology analysis."""

from dataclasses import dataclass
import numpy as np

from grain_analysis.config import BoundaryConfig


@dataclass(slots=True)
class BoundaryTopologyResult:
    """Incidence tables and extracted GB/TJ signatures for one frame."""

    gban: np.ndarray
    gb_atom_indices: np.ndarray
    orig_incidence: np.ndarray
    active_incidence: np.ndarray
    gb_signatures: np.ndarray
    tj_signatures: np.ndarray
    triple_junction_mask: np.ndarray


class BoundaryTopologyAnalyzer:
    """Classifies grain boundary atoms by adjacent grains (GB vs triple junction)."""

    def __init__(self, config: BoundaryConfig) -> None:
        self._cfg = config

    def analyze(
        self,
        atom_grain_ids: np.ndarray,
        gb_fractions: np.ndarray,
        surface_neighbor_pairs: np.ndarray,
        max_original_grain_id: int,
        tracked_gb_signatures: np.ndarray | None,
        tracked_tj_signatures: np.ndarray | None,
    ) -> BoundaryTopologyResult:
        n_atoms = atom_grain_ids.shape[0]
        gb_indices = np.flatnonzero(atom_grain_ids == -1)
        n_gb = gb_indices.size

        orig_cols = max(int(max_original_grain_id), 2)
        active_grains = np.unique(atom_grain_ids[atom_grain_ids > 0])
        active_cols = int(active_grains.size) + 2

        orig_table = np.zeros((n_gb, orig_cols), dtype=np.int16)
        active_table = np.zeros((n_gb, active_cols), dtype=np.int16)

        if n_gb > 0 and surface_neighbor_pairs.size > 0:
            self._populate_incidence(
                n_atoms=n_atoms,
                gb_indices=gb_indices,
                atom_grain_ids=atom_grain_ids,
                surface_neighbor_pairs=surface_neighbor_pairs,
                max_original_grain_id=orig_cols,
                active_grains=active_grains,
                orig_table=orig_table,
                active_table=active_table,
            )

        orig_table[:, orig_cols - 1] = orig_table[:, : orig_cols - 1].sum(axis=1)
        active_table[:, active_cols - 1] = active_table[:, : active_cols - 1].sum(axis=1)

        if tracked_gb_signatures is None:
            gb_sigs = self._unique_rows_with_degree(orig_table, degree=2)
        else:
            gb_sigs = tracked_gb_signatures

        if tracked_tj_signatures is None:
            tj_sigs = self._unique_rows_with_degree(orig_table, degree=3)
        else:
            tj_sigs = tracked_tj_signatures

        gban = np.zeros(n_atoms, dtype=np.float64)
        gban[gb_indices] = active_table[:, active_cols - 1]
        tj_mask = active_table[:, active_cols - 1] > 2

        return BoundaryTopologyResult(
            gban=gban,
            gb_atom_indices=gb_indices,
            orig_incidence=orig_table,
            active_incidence=active_table,
            gb_signatures=gb_sigs,
            tj_signatures=tj_sigs,
            triple_junction_mask=tj_mask,
        )

    @staticmethod
    def _populate_incidence(
        n_atoms: int,
        gb_indices: np.ndarray,
        atom_grain_ids: np.ndarray,
        surface_neighbor_pairs: np.ndarray,
        max_original_grain_id: int,
        active_grains: np.ndarray,
        orig_table: np.ndarray,
        active_table: np.ndarray,
    ) -> None:
        gb_row_of = np.full(n_atoms, -1, dtype=np.intp)
        gb_row_of[gb_indices] = np.arange(gb_indices.size, dtype=np.intp)

        u_surf = surface_neighbor_pairs[:, 0]
        v_nbr = surface_neighbor_pairs[:, 1]
        gb_rows = gb_row_of[v_nbr]
        valid = gb_rows >= 0
        if not np.any(valid):
            return

        rows = gb_rows[valid]
        gids = atom_grain_ids[u_surf[valid]].astype(np.int64)

        orig_mask = (gids >= 2) & (gids <= max_original_grain_id)
        if np.any(orig_mask):
            orig_table[rows[orig_mask], gids[orig_mask] - 2] = 1

        if active_grains.size > 0:
            max_active_gid = int(active_grains[-1])
            gid_to_col = np.full(max_active_gid + 1, -1, dtype=np.intp)
            gid_to_col[active_grains] = np.arange(active_grains.size, dtype=np.intp)
            valid_gid = (gids >= 0) & (gids <= max_active_gid)
            if np.any(valid_gid):
                cols = gid_to_col[gids[valid_gid]]
                in_active = cols >= 0
                if np.any(in_active):
                    active_table[rows[valid_gid][in_active], cols[in_active]] = 1

    @staticmethod
    def _unique_rows_with_degree(table: np.ndarray, degree: int) -> np.ndarray:
        if table.shape[0] == 0:
            return np.empty((0, table.shape[1]), dtype=table.dtype)
        subset = np.ascontiguousarray(table[table[:, -1] == degree])
        if subset.shape[0] == 0:
            return np.empty((0, table.shape[1]), dtype=table.dtype)
        row_bytes = subset.shape[1] * subset.dtype.itemsize
        packed = subset.view(np.dtype((np.void, row_bytes))).ravel()
        _, unique_idx = np.unique(packed, return_index=True)
        return subset[unique_idx].copy()


def group_rows_by_signature(
    table: np.ndarray,
    signatures: np.ndarray,
) -> dict[int, np.ndarray]:
    """Match rows of `table` against `signatures` in O(N) using raw byte keys."""
    if table.shape[0] == 0 or signatures.shape[0] == 0:
        return {}

    row_bytes = table.shape[1] * table.dtype.itemsize
    sig_view = np.ascontiguousarray(signatures, dtype=table.dtype).view(
        np.dtype((np.void, row_bytes))
    ).ravel()
    tab_view = np.ascontiguousarray(table).view(
        np.dtype((np.void, row_bytes))
    ).ravel()

    sig_to_id = {bytes(s): idx for idx, s in enumerate(sig_view)}
    # Filter to rows that actually appear in signatures before grouping
    matched_rows: list[int] = []
    matched_sigs: list[int] = []
    for row_idx, key in enumerate(tab_view):
        sig_id = sig_to_id.get(bytes(key))
        if sig_id is not None:
            matched_rows.append(row_idx)
            matched_sigs.append(sig_id)

    if not matched_rows:
        return {}

    sig_arr = np.array(matched_sigs, dtype=np.intp)
    row_arr = np.array(matched_rows, dtype=np.intp)
    order = np.argsort(sig_arr, kind="mergesort")
    sig_arr = sig_arr[order]
    row_arr = row_arr[order]
    unique_sigs, starts, counts = np.unique(
        sig_arr, return_index=True, return_counts=True
    )
    return {
        int(sig_id): row_arr[start : start + count]
        for sig_id, start, count in zip(unique_sigs, starts, counts)
    }
