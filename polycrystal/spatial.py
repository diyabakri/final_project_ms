"""Spatial post-processing: quad junction detection and overlap removal."""

import sys
from typing import Dict, List, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .models import MAXGINCELL, AtomCloud, PolycrystalConfig, QuadJunctions, SimulationBox


class QuadJunctionLocator:
    def __init__(self, mode_per_clr: int) -> None:
        self._mode_per_clr = mode_per_clr

    def locate(
        self, atoms: AtomCloud, box: SimulationBox, rng: np.random.Generator
    ) -> QuadJunctions:
        quadcell, quadcellg = self._find_candidate_cells(atoms)
        quad_check = self._resolve_neighbors(quadcell, quadcellg, box, rng)
        nper = int(np.count_nonzero(quad_check == 1))
        return QuadJunctions(
            quadcell=quadcell,
            quadcellg=quadcellg,
            quad_check=quad_check,
            nper=nper,
        )

    @staticmethod
    def _find_candidate_cells(atoms: AtomCloud) -> Tuple[np.ndarray, np.ndarray]:
        candidate_cells = np.flatnonzero(atoms.nincell >= 4)
        if candidate_cells.size == 0:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty

        order = np.argsort(atoms.cell_of_atom, kind="stable")
        sorted_cells = atoms.cell_of_atom[order]
        sorted_grains = atoms.ngrain[order]
        starts = np.searchsorted(sorted_cells, candidate_cells, side="left")
        ends = np.searchsorted(sorted_cells, candidate_cells, side="right")

        quad_cells: List[int] = []
        quad_counts: List[int] = []
        for icell, s, e in zip(candidate_cells, starts, ends):
            seen = set()
            for g in sorted_grains[s:e]:
                gi = int(g)
                if gi != 0 and gi not in seen:
                    seen.add(gi)
                    if len(seen) == MAXGINCELL:
                        break
            if len(seen) >= 4:
                quad_cells.append(int(icell))
                quad_counts.append(len(seen))

        return np.array(quad_cells, dtype=np.int32), np.array(quad_counts, dtype=np.int32)

    def _resolve_neighbors(
        self,
        quadcell: np.ndarray,
        quadcellg: np.ndarray,
        box: SimulationBox,
        rng: np.random.Generator,
    ) -> np.ndarray:
        nquad = int(quadcell.size)
        quad_check = np.zeros(nquad, dtype=np.int32)
        if nquad == 0:
            return quad_check

        cell_to_quad = {int(c): idx for idx, c in enumerate(quadcell.tolist())}
        nchecked = 0
        iper = 0
        threshold = int(nquad * 0.8)

        while nchecked < nquad:
            if nchecked < threshold:
                iper = int(rng.random() * (nquad - 1))
            else:
                iper = (iper + 1) % nquad

            if quad_check[iper] != 0:
                continue

            nchecked += self._evaluate_point(
                iper, quadcell, quadcellg, quad_check, cell_to_quad, box
            )
            if quad_check[iper] == 0:
                quad_check[iper] = 1
                nchecked += 1

        return quad_check

    def _evaluate_point(
        self,
        iper: int,
        quadcell: np.ndarray,
        quadcellg: np.ndarray,
        quad_check: np.ndarray,
        cell_to_quad: Dict[int, int],
        box: SimulationBox,
    ) -> int:
        newly_checked = 0
        icell = int(quadcell[iper])
        for icell2 in box.neicell[icell]:
            if icell2 == icell:
                continue
            other = cell_to_quad.get(int(icell2))
            if other is None or quad_check[other] < 0:
                continue

            delta, rejected = self._apply_clearing_rule(iper, other, quadcellg, quad_check)
            newly_checked += delta
            if rejected:
                break
        return newly_checked

    def _apply_clearing_rule(
        self,
        iper: int,
        other: int,
        quadcellg: np.ndarray,
        quad_check: np.ndarray,
    ) -> Tuple[int, bool]:
        if self._mode_per_clr not in (1, 2):
            return 0, False

        delta = 0
        if quadcellg[other] >= quadcellg[iper]:
            if quad_check[other] == 0:
                delta += 1
            quad_check[other] = 1
            if self._mode_per_clr == 1 or quadcellg[iper] < 5:
                quad_check[iper] = -1
                return delta + 1, True
            return delta, False

        if self._mode_per_clr == 1 or quadcellg[other] < 5:
            if quad_check[other] == 0:
                delta += 1
            quad_check[other] = -1
        return delta, False


class OverlapRemover:
    def __init__(self, config: PolycrystalConfig) -> None:
        self._rcut2, self._rcutp2, self._max_rcut = self._compute_cutoffs(config)

    @staticmethod
    def _compute_cutoffs(cfg: PolycrystalConfig) -> Tuple[float, float, float]:
        factor = 0.6 if cfg.nbase == 4 else (0.74 if cfg.nbase == 2 else 0.95)
        rcut = factor * cfg.a0
        rcutp = 0.74 * cfg.ab0
        return rcut * rcut, rcutp * rcutp, max(rcut, rcutp)

    def remove(self, atoms: AtomCloud, box: SimulationBox) -> None:
        if atoms.count == 0:
            return

        pairs = self._find_close_pairs(atoms, box)
        if pairs.size == 0:
            return

        adj = self._build_adjacency(pairs, atoms, box)
        if not adj:
            return

        involved = np.fromiter(adj.keys(), dtype=np.int32)
        order = np.lexsort((involved, atoms.cell_of_atom[involved]))
        self._mark_removed(involved[order], adj, atoms.nlabel)

    def _find_close_pairs(self, atoms: AtomCloud, box: SimulationBox) -> np.ndarray:
        box_arr = np.array([box.xl, box.yl, box.zl], dtype=np.float64)
        half = np.array([box.xlhalf, box.ylhalf, box.zlhalf], dtype=np.float64)
        coords = np.column_stack((atoms.xd, atoms.yd, atoms.zd)).astype(np.float64)
        wrapped = (coords + half) % box_arr
        wrapped[wrapped >= box_arr] = 0.0
        tree = cKDTree(wrapped, boxsize=box_arr)
        return tree.query_pairs(r=self._max_rcut * (1.0 + 1e-5), output_type="ndarray")

    def _build_adjacency(
        self, pairs: np.ndarray, atoms: AtomCloud, box: SimulationBox
    ) -> Dict[int, List[Tuple[int, float]]]:
        u, v = pairs[:, 0], pairs[:, 1]
        rpx = box.periodr(atoms.xd[v] - atoms.xd[u], box.xl)
        rpy = box.periodr(atoms.yd[v] - atoms.yd[u], box.yl)
        rpz = box.periodr(atoms.zd[v] - atoms.zd[u], box.zl)
        rr = rpx * rpx + rpy * rpy + rpz * rpz

        close = rr < max(self._rcut2, self._rcutp2)
        if not np.any(close):
            return {}

        adj: Dict[int, List[Tuple[int, float]]] = {}
        for a, b, d2 in zip(u[close].tolist(), v[close].tolist(), rr[close].tolist()):
            adj.setdefault(a, []).append((b, d2))
            adj.setdefault(b, []).append((a, d2))
        return adj

    def _mark_removed(
        self,
        ordered_atoms: np.ndarray,
        adj: Dict[int, List[Tuple[int, float]]],
        nlabel: np.ndarray,
    ) -> None:
        for idx in ordered_atoms.tolist():
            lbl1 = int(nlabel[idx])
            if lbl1 == 0:
                continue
            for nb, d2 in adj[idx]:
                lbl2 = int(nlabel[nb])
                if lbl1 > 0 and lbl2 > 0 and d2 < self._rcut2:
                    nlabel[nb] = 0
                elif lbl1 < 0 and lbl2 > 0 and d2 < self._rcut2:
                    nlabel[nb] = 0
                elif lbl1 > 0 and lbl2 < 0 and d2 < self._rcut2:
                    nlabel[idx] = 0
                    break
                elif lbl1 < 0 and lbl2 < 0 and d2 < self._rcutp2:
                    nlabel[nb] = 0
                    print(f"two percp atoms too close: {idx} {nb} {d2}", file=sys.stderr)
