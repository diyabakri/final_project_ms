"""Data module for per-atom displacement calculations."""

from __future__ import annotations

import numpy as np

from .memory import realloc_r1d, realloc_r2d

kcalc_dr: bool = False
dr_min: float = 0.0

dxp: np.ndarray | None = None
drp: np.ndarray | None = None
dxp_cm: np.ndarray | None = None
drp_cm: np.ndarray | None = None


def alloc_comp_dr(natoms: int) -> None:
    """Allocate or reuse displacement arrays if enabled."""
    global dxp, drp, dxp_cm, drp_cm
    if kcalc_dr:
        dxp = realloc_r2d(dxp, natoms, 3)
        dxp.fill(0.0)
        drp = realloc_r1d(drp, natoms)
        drp.fill(0.0)
        dxp_cm = realloc_r2d(dxp_cm, natoms, 3)
        dxp_cm.fill(0.0)
        drp_cm = realloc_r1d(drp_cm, natoms)
        drp_cm.fill(0.0)


def close_comp_dr() -> None:
    """Release displacement arrays."""
    global dxp, drp, dxp_cm, drp_cm
    dxp = drp = dxp_cm = drp_cm = None
