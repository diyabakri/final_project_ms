"""Local bond-orientation angles relative to the Z-axis."""

from __future__ import annotations

import numpy as np

from . import comp_rotz_com as crc
from . import frame as fr
from .int_str import int2str
from .read_dump_lmps import prnt_dump_header


def get_rotz() -> None:
    """Compute orientation angles for all atoms (stub matches original Fortran)."""
    if crc.rotz is not None:
        crc.rotz.fill(0.0)


def calc_rotz(i_atom: int) -> np.ndarray:
    """Return orientation vector for atom i_atom (stub matches original Fortran)."""
    return np.zeros(crc.dim_orient, dtype=np.float32)


def pre_calc_rotz(nround: int) -> None:
    crc.alloc_comp_rotz(fr.natoms)


def prnt_rotz() -> None:
    flag_rotz = crc.kcalc_rotz and crc.dim_orient > 0
    add_header = "".join(f" rotz{i + 1}" for i in range(crc.dim_orient)) if flag_rotz else ""
    outfile_name = f"rotz.{int2str(fr.iframetime)}.dmo"
    xp = fr.xp
    atypes = fr.atomtype
    rotz = crc.rotz
    lines = [
        f"{atypes[i]:3d} {i + 1:8d} {xp[i, 0]:10.3f} {xp[i, 1]:10.3f} {xp[i, 2]:10.3f}"
        + "".join(f" {rotz[i, j]:10.3f}" for j in range(crc.dim_orient))
        + "\n"
        for i in range(fr.natoms)
    ]
    with open(outfile_name, "w", encoding="utf-8", buffering=1 << 20) as f:
        prnt_dump_header(f, add_header)
        f.writelines(lines)
