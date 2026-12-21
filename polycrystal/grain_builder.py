"""Grain orientation, neighbor sorting, and vectorized lattice building."""

from typing import Tuple

import numpy as np

from .geometry import basis_vectors, rotation_matrix
from .models import MAXNINCELL, AtomCloud, GrainSet, PolycrystalConfig, SimulationBox


def generate_orientations(
    nseed: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    theta = np.zeros(nseed, dtype=np.float32)
    phi = np.zeros(nseed, dtype=np.float32)
    psi = np.zeros(nseed, dtype=np.float32)
    if nseed > 1:
        angles = rng.random((nseed - 1, 3))
        theta[1:] = (angles[:, 0] * np.pi).astype(np.float32)
        phi[1:] = (angles[:, 1] * 2.0 * np.pi).astype(np.float32)
        psi[1:] = (angles[:, 2] * 2.0 * np.pi).astype(np.float32)
    return theta, phi, psi


def sort_grain_distances(xyz: np.ndarray, box: SimulationBox) -> np.ndarray:
    gindx, _ = sort_grain_distances_with_values(xyz, box)
    return gindx


def sort_grain_distances_with_values(
    xyz: np.ndarray, box: SimulationBox
) -> Tuple[np.ndarray, np.ndarray]:
    coords = xyz.astype(np.float64)
    diff = coords[None, :, :] - coords[:, None, :]
    rx = box.periodr(diff[:, :, 0], box.xl)
    ry = box.periodr(diff[:, :, 1], box.yl)
    rz = box.periodr(diff[:, :, 2], box.zl)
    r2 = rx * rx + ry * ry + rz * rz
    gindx = np.argsort(r2, axis=1, kind="stable").astype(np.int32)
    gdist = np.sqrt(np.take_along_axis(r2, gindx, axis=1))
    return gindx, gdist


class GrainBuilder:
    def __init__(self, config: PolycrystalConfig) -> None:
        self._cfg = config
        self._ag_clstr = set(config.ag_clstr)

    def build(self, grains: GrainSet, box: SimulationBox) -> AtomCloud:
        d0 = 1.4 * self._cfg.d
        if d0 >= box.xl or d0 >= box.yl or d0 >= box.zl:
            raise ValueError(f"Sim cell too small for chosen grain size: {d0} vs {box.xl}")

        d02 = d0 * d0
        skind2 = (1.5 * self._cfg.a0 / np.sqrt(2.0)) ** 2
        xyz64 = grains.xyz.astype(np.float64)

        xd_parts, yd_parts, zd_parts, grain_parts, label_parts = [], [], [], [], []
        grain_cum_counts = np.zeros(grains.count, dtype=np.int32)
        running_total = 0
        for i in range(grains.count):
            x, y, z = self._build_single_grain(i, grains, xyz64, box, d0, d02, skind2)
            running_total += int(x.size)
            grain_cum_counts[i] = running_total
            if x.size == 0:
                continue
            label_val = 2 if i in self._ag_clstr else 1
            xd_parts.append(x)
            yd_parts.append(y)
            zd_parts.append(z)
            grain_parts.append(np.full(x.size, i, dtype=np.int32))
            label_parts.append(np.full(x.size, label_val, dtype=np.int32))

        if not xd_parts:
            return AtomCloud(
                xd=np.empty(0, dtype=np.float32),
                yd=np.empty(0, dtype=np.float32),
                zd=np.empty(0, dtype=np.float32),
                ngrain=np.empty(0, dtype=np.int32),
                nlabel=np.empty(0, dtype=np.int32),
                cell_of_atom=np.empty(0, dtype=np.int32),
                nincell=np.zeros(box.nlink, dtype=np.int32),
                grain_cum_counts=grain_cum_counts,
            )

        xd = np.concatenate(xd_parts)
        yd = np.concatenate(yd_parts)
        zd = np.concatenate(zd_parts)
        ngrain = np.concatenate(grain_parts)
        nlabel = np.concatenate(label_parts)
        cell_of_atom, nincell = self._assign_cells(xd, yd, zd, box)
        return AtomCloud(xd, yd, zd, ngrain, nlabel, cell_of_atom, nincell, grain_cum_counts)

    def _build_single_grain(
        self,
        grain_idx: int,
        grains: GrainSet,
        xyz64: np.ndarray,
        box: SimulationBox,
        d0: float,
        d02: float,
        skind2: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rot = rotation_matrix(
            float(grains.theta[grain_idx]),
            float(grains.phi[grain_idx]),
            float(grains.psi[grain_idx]),
        )
        vmat = rot[:, [0, 2, 1]]
        bases = basis_vectors(self._cfg.nbase, rot)
        a_use = self._cfg.a02 if grain_idx in self._ag_clstr else self._cfg.a0

        m = min(box.nxl, int(np.ceil(d0 / a_use)) + 1)
        grid_1d = np.arange(-m, m + 1, dtype=np.float64)
        iz_g, iy_g, ix_g = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
        rot_ijk = np.column_stack((ix_g.ravel(), iy_g.ravel(), iz_g.ravel())) @ vmat.T

        seed_pos = xyz64[grain_idx]
        neighbor_xyz = xyz64[grains.gindx[grain_idx, 1 : grains.count]]

        xs, ys, zs = [], [], []
        for ibase in range(self._cfg.nbase):
            disp = a_use * (rot_ijk + bases[ibase])
            mask = np.einsum("ij,ij->i", disp, disp) <= d02
            if not np.any(mask):
                continue

            pos = disp[mask] + seed_pos
            xdd = self._wrap_axis(pos[:, 0], box.xcentr, box.xl, box.xlhalf)
            ydd = self._wrap_axis(pos[:, 1], box.ycentr, box.yl, box.ylhalf)
            zdd = self._wrap_axis(pos[:, 2], box.zcentr, box.zl, box.zlhalf)
            xdd, ydd, zdd = self._prune_by_voronoi(
                xdd, ydd, zdd, seed_pos, neighbor_xyz, box, skind2
            )
            if xdd.size > 0:
                xs.append(xdd.astype(np.float32))
                ys.append(ydd.astype(np.float32))
                zs.append(zdd.astype(np.float32))

        if not xs:
            empty = np.empty(0, dtype=np.float32)
            return empty, empty, empty
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)

    @staticmethod
    def _wrap_axis(coord: np.ndarray, center: float, length: float, half: float) -> np.ndarray:
        delta = coord - center
        coord = np.where(delta >= half, coord - length, coord)
        return np.where(delta < -half, coord + length, coord)

    @staticmethod
    def _prune_by_voronoi(
        xdd: np.ndarray,
        ydd: np.ndarray,
        zdd: np.ndarray,
        seed_pos: np.ndarray,
        neighbor_xyz: np.ndarray,
        box: SimulationBox,
        skind2: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rx = box.periodr(xdd - seed_pos[0], box.xl)
        ry = box.periodr(ydd - seed_pos[1], box.yl)
        rz = box.periodr(zdd - seed_pos[2], box.zl)
        rd = rx * rx + ry * ry + rz * rz

        for start in range(0, len(neighbor_xyz), 16):
            if xdd.size == 0:
                break
            nb = neighbor_xyz[start : start + 16]
            rnx = box.periodr(xdd[:, None] - nb[None, :, 0], box.xl)
            rny = box.periodr(ydd[:, None] - nb[None, :, 1], box.yl)
            rnz = box.periodr(zdd[:, None] - nb[None, :, 2], box.zl)
            rr = rnx * rnx + rny * rny + rnz * rnz
            keep = ~np.any(rr < (rd[:, None] - skind2), axis=1)
            if not np.all(keep):
                xdd, ydd, zdd, rd = xdd[keep], ydd[keep], zdd[keep], rd[keep]
        return xdd, ydd, zdd

    @staticmethod
    def _assign_cells(
        xd: np.ndarray, yd: np.ndarray, zd: np.ndarray, box: SimulationBox
    ) -> Tuple[np.ndarray, np.ndarray]:
        i1 = np.minimum((((box.xlhalf + xd) / box.xl) * box.numlinkx).astype(np.int32), box.numlinkx - 1)
        j1 = np.minimum((((box.ylhalf + yd) / box.yl) * box.numlinky).astype(np.int32), box.numlinky - 1)
        k1 = np.minimum((((box.zlhalf + zd) / box.zl) * box.numlinkz).astype(np.int32), box.numlinkz - 1)

        if np.any(i1 < 0) or np.any(j1 < 0) or np.any(k1 < 0):
            raise ValueError("Atom fell outside link cell bounds during grain building.")

        cell_of_atom = (i1 + box.numlinkx * j1 + box.numlinkx * box.numlinky * k1).astype(np.int32)
        nincell = np.bincount(cell_of_atom, minlength=box.nlink).astype(np.int32)
        if np.any(nincell > MAXNINCELL):
            bad = int(np.argmax(nincell))
            raise RuntimeError(f"Too many atoms in cell {bad}: {nincell[bad]} > {MAXNINCELL}")
        return cell_of_atom, nincell
