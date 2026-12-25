"""Grain seed placement strategies (OCP/DIP via SeedStrategy protocol)."""

from typing import Callable, Protocol

import numpy as np

from .geometry import basis_vectors, rotation_matrix
from .models import PolycrystalConfig, SimulationBox


class SeedStrategy(Protocol):
    def generate(self, box: SimulationBox, rng: np.random.Generator) -> np.ndarray:
        """Return (nseed, 3) float32 grain seed coordinates."""
        ...


class RandomSeedStrategy:
    def __init__(
        self,
        nseed: int,
        d: float,
        itermax: int = 1_000_000,
        reporter: Callable[[str], None] | None = None,
    ) -> None:
        self._nseed = nseed
        self._d = d
        self._itermax = itermax
        self._reporter = reporter

    def generate(self, box: SimulationBox, rng: np.random.Generator) -> np.ndarray:
        xyz = np.zeros((self._nseed, 3), dtype=np.float32)
        dmin2 = (0.85 * self._d) ** 2
        half_box = np.array([box.xlhalf, box.ylhalf, box.zlhalf], dtype=np.float64)

        for i in range(1, self._nseed):
            iter_count = 0
            while True:
                pos = ((2.0 * rng.random(3) - 1.0) * half_box).astype(np.float32)
                if iter_count > self._itermax:
                    iter_count = 0
                    dmin2 *= 0.95
                    if self._reporter is not None:
                        self._reporter(f" dmin reduced to {np.sqrt(dmin2)}")
                    if np.sqrt(dmin2) < self._d * 0.5:
                        raise RuntimeError("Failed to place random grain seeds within dmin bound.")

                diff = pos - xyz[:i]
                rx = box.periodr(diff[:, 0], box.xl)
                ry = box.periodr(diff[:, 1], box.yl)
                rz = box.periodr(diff[:, 2], box.zl)
                if np.all(rx * rx + ry * ry + rz * rz >= dmin2):
                    xyz[i] = pos
                    if self._reporter is not None:
                        self._reporter(f" got grain {i + 1} out of {self._nseed}")
                    break
                iter_count += 1
        return xyz


class LatticeSeedStrategy:
    def __init__(self, n_lat_grains: int, n_lat_base: int, a0: float, d: float) -> None:
        self._n_lat_grains = n_lat_grains
        self._n_lat_base = n_lat_base
        self._noise_scale = max(a0, d / 20.0)

    def generate(self, box: SimulationBox, rng: np.random.Generator) -> np.ndarray:
        rot = rotation_matrix(
            (30.0 / 180.0) * np.pi,
            (30.0 / 360.0) * 2.0 * np.pi,
            (30.0 / 360.0) * 2.0 * np.pi,
        )
        base = basis_vectors(self._n_lat_base, rot)
        grid = np.arange(1, self._n_lat_grains + 1, dtype=np.float64)
        ix, iy, iz = np.meshgrid(grid, grid, grid, indexing="ij")
        lat_pts = np.column_stack((ix.ravel(), iy.ravel(), iz.ravel())) @ rot.T

        # Broadcast (n_cells, 1, 3) + (1, n_lat_base, 3) -> (nseed, 3)
        shifts = (lat_pts[:, None, :] + base[None, :, :] + 0.25).reshape(-1, 3)
        half = np.array([box.xlhalf, box.ylhalf, box.zlhalf], dtype=np.float64)
        noise = (rng.random(shifts.shape) - 0.5) * self._noise_scale
        raw = half + box.a_lat_grains * shifts + noise

        xyz = np.empty_like(raw, dtype=np.float32)
        xyz[:, 0] = box.periodr(raw[:, 0], box.xl)
        xyz[:, 1] = box.periodr(raw[:, 1], box.yl)
        xyz[:, 2] = box.periodr(raw[:, 2], box.zl)
        return xyz


def create_seed_strategy(
    cfg: PolycrystalConfig, reporter: Callable[[str], None] | None = None
) -> SeedStrategy:
    if cfg.key_seed == 1:
        return RandomSeedStrategy(nseed=cfg.max_grains or 1, d=cfg.d, reporter=reporter)
    n_lat_base = 4 if cfg.key_seed == 2 else 2
    return LatticeSeedStrategy(
        n_lat_grains=cfg.n_lat_grains,
        n_lat_base=n_lat_base,
        a0=cfg.a0,
        d=cfg.d,
    )
