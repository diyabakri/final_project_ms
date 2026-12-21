"""Data module for local bond-orientation (rotz) storage."""

from __future__ import annotations

import numpy as np

from .memory import realloc_r2d

dim_orient: int = 2
nreq_rotz: int = 0
kcalc_rotz: bool = False
rotz: np.ndarray | None = None


def alloc_comp_rotz(natoms: int) -> None:
    global rotz
    if kcalc_rotz:
        rotz = realloc_r2d(rotz, natoms, dim_orient)
        rotz.fill(0.0)


def close_comp_rotz() -> None:
    global rotz
    rotz = None
