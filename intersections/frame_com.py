"""Per-atom compute arrays and cluster mode configuration."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .memory import realloc_i1d, realloc_r1d

# Per-atom compute arrays
c_cna: np.ndarray | None = None
a_cna: np.ndarray | None = None
c_mol: np.ndarray | None = None
c_cnt: np.ndarray | None = None
a_cnt: np.ndarray | None = None
a_cntv: np.ndarray | None = None
p_type: np.ndarray | None = None
clstr: np.ndarray | None = None

# Scalar parameters
kapower: float = 1
rc_avg: float = 0.0
rc_avgcna: float = 0.0
rc_avgcnt: float = 0.0
rc_ptype: float = 0.0
nreq_acnt: int = 11
p_type_target: int = 0

# Read / compute switches
kread_cna: bool = False
kavrg_cna: bool = False
kcalc_cna: bool = False
kread_cnt: bool = False
kavrg_cnt: bool = False
kcalc_cnt: bool = False
kread_mol: bool = False
kcalc_ptype: bool = False

# Cluster state
k_clstr: bool = False
nclstr: int = 0

# Default neighbour-list capacity
max_n_nei: int = 48


@dataclass
class ModeClstr:
    """Cluster / grain identification parameters."""

    rc: float = 0.0
    mode: int = 0
    saf: float = 0.0
    itarget: int = 0
    bound_val: float = -1.0
    cond_lt: bool = True


mode_clstr: ModeClstr = ModeClstr()


def alloc_frame_com(natoms: int) -> None:
    """Allocate or reuse enabled per-atom compute arrays."""
    global c_cna, a_cna, clstr, c_cnt, a_cnt, a_cntv, p_type, c_mol

    if kcalc_cna or kread_cna:
        c_cna = realloc_i1d(c_cna, natoms)
    if kavrg_cna:
        a_cna = realloc_i1d(a_cna, natoms)
    if k_clstr:
        clstr = realloc_i1d(clstr, natoms)
    if kcalc_cnt or kread_cnt:
        c_cnt = realloc_r1d(c_cnt, natoms)
    if kavrg_cnt:
        a_cnt = realloc_r1d(a_cnt, natoms)
        a_cntv = realloc_r1d(a_cntv, natoms)
    if kcalc_ptype:
        p_type = realloc_r1d(p_type, natoms)
    if kread_mol:
        c_mol = realloc_i1d(c_mol, natoms)


def close_frame_com() -> None:
    """Release per-atom compute arrays."""
    global c_cna, a_cna, clstr, c_cnt, a_cnt, a_cntv, p_type, c_mol
    c_cna = a_cna = clstr = c_cnt = a_cnt = a_cntv = p_type = c_mol = None
