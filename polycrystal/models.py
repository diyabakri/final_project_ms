"""Domain value objects and data containers for polycrystal generation."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import numpy as np

MAXNINCELL = 100
MAXGINCELL = 5


@dataclass(frozen=True)
class PolycrystalConfig:
    a0: float = 3.3
    a02: float = 3.3
    ab0: float = 3.3
    d: float = 80.0
    d_per: float = 0.0
    key_seed: int = 2  # 1=random, 2=fcc+noise, 3=bcc+noise
    n_lat_grains: int = 2
    mode_per_clr: int = 2
    nbase: int = 2  # 4=FCC, 2=BCC, 1=SC
    seed: int = 12345
    max_grains: int | None = None
    ag_clstr: Tuple[int, ...] = (15,)
    output_dir: Path = field(default_factory=lambda: Path("."))


@dataclass(frozen=True)
class SimulationBox:
    nxl: int
    xl: float
    yl: float
    zl: float
    xlhalf: float
    ylhalf: float
    zlhalf: float
    numlinkx: int
    numlinky: int
    numlinkz: int
    nlink: int
    neicell: np.ndarray
    a_lat_grains: float
    xcentr: float = 0.0
    ycentr: float = 0.0
    zcentr: float = 0.0

    @classmethod
    def from_config(cls, cfg: PolycrystalConfig) -> "SimulationBox":
        a_lat_grains = cfg.d * float(np.sqrt(2.0))
        nxl = int(np.round(float(cfg.n_lat_grains) * a_lat_grains / cfg.a0))
        dcell = 1.5 * cfg.a0
        xl = cfg.a0 * float(nxl)
        numlinkx = int(xl / dcell)
        numlinky = numlinkx
        numlinkz = numlinkx
        nlink = numlinkx * numlinky * numlinkz
        neicell = cls._build_neighbor_table(numlinkx, numlinky, numlinkz)
        return cls(
            nxl=nxl,
            xl=xl,
            yl=xl,
            zl=xl,
            xlhalf=xl * 0.5,
            ylhalf=xl * 0.5,
            zlhalf=xl * 0.5,
            numlinkx=numlinkx,
            numlinky=numlinky,
            numlinkz=numlinkz,
            nlink=nlink,
            neicell=neicell,
            a_lat_grains=a_lat_grains,
        )

    @staticmethod
    def _build_neighbor_table(nx: int, ny: int, nz: int) -> np.ndarray:
        nlink = nx * ny * nz
        idx = np.arange(nlink, dtype=np.int32)
        xy = nx * ny
        k0 = idx // xy
        rem = idx % xy
        j0 = rem // nx
        i0 = rem % nx

        offsets = np.array(
            [(di, dj, dk) for di in (-1, 0, 1) for dj in (-1, 0, 1) for dk in (-1, 0, 1)],
            dtype=np.int32,
        )
        i1 = (i0[:, None] + offsets[:, 0]) % nx
        j1 = (j0[:, None] + offsets[:, 1]) % ny
        k1 = (k0[:, None] + offsets[:, 2]) % nz
        return i1 + nx * j1 + xy * k1

    @staticmethod
    def periodr(x: np.ndarray, length: float) -> np.ndarray:
        half = length * 0.5
        return np.where(np.abs(x) > half, x - np.sign(x) * length, x)

    @staticmethod
    def periodr_scalar(x: float, length: float) -> float:
        if abs(x) > length * 0.5:
            return x - float(np.sign(x)) * length
        return x

    def cell_coords(self, ind: int) -> Tuple[int, int, int]:
        xy = self.numlinkx * self.numlinky
        kr = ind % xy
        k = (ind - kr) // xy
        jr = kr % self.numlinkx
        j = (kr - jr) // self.numlinkx
        i = jr
        if i >= self.numlinkx or j >= self.numlinky or i < 0 or j < 0 or k < 0:
            raise ValueError(
                f"Invalid cell index {ind}: ({i}, {j}, {k}) vs ({self.numlinkx}, {self.numlinky})"
            )
        return i, j, k


@dataclass(frozen=True)
class GrainSet:
    xyz: np.ndarray
    theta: np.ndarray
    phi: np.ndarray
    psi: np.ndarray
    gindx: np.ndarray
    gdist: np.ndarray | None = None

    @property
    def count(self) -> int:
        return int(self.xyz.shape[0])


@dataclass
class AtomCloud:
    xd: np.ndarray
    yd: np.ndarray
    zd: np.ndarray
    ngrain: np.ndarray
    nlabel: np.ndarray
    cell_of_atom: np.ndarray
    nincell: np.ndarray
    grain_cum_counts: np.ndarray | None = None

    @property
    def count(self) -> int:
        return int(self.xd.size)


@dataclass(frozen=True)
class QuadJunctions:
    quadcell: np.ndarray
    quadcellg: np.ndarray
    quad_check: np.ndarray
    nper: int
