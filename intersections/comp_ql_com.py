"""Data module for bond-orientational order parameters (q_l, w_l)."""

from __future__ import annotations

import numpy as np

from .memory import realloc_r2d

ql_lmax: int = 8
ql_req: int = 0
wl_req: int = 0
nreq_ql: int = 0

kcalc_ql: bool = False
kcalc_wl: bool = False

ql: np.ndarray | None = None
wl: np.ndarray | None = None


def alloc_comp_ql(natoms: int) -> None:
    """Allocate or reuse ql / wl arrays."""
    global ql, wl
    if kcalc_ql:
        ql = realloc_r2d(ql, natoms, ql_req)
        ql.fill(0.0)
    if kcalc_wl:
        wl = realloc_r2d(wl, natoms, wl_req)
        wl.fill(0.0)


def close_comp_ql() -> None:
    global ql, wl
    ql = wl = None
