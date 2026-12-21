"""Per-frame atomic state and vectorized PBC-aware geometry operations."""

from __future__ import annotations

import numpy as np

from . import global_ as glb
from .memory import realloc_i1d, realloc_r2d

# ---------------------------------------------------------------------------
# Per-atom arrays
# ---------------------------------------------------------------------------
xp: np.ndarray | None = None        # float32[natoms, 3]
vxp: np.ndarray | None = None       # float32[natoms, 3]
atomtype: np.ndarray | None = None  # int32[natoms]

# Snapshots
xp0: np.ndarray | None = None
xpp: np.ndarray | None = None

# ---------------------------------------------------------------------------
# Box / geometry state
# ---------------------------------------------------------------------------
pbc: np.ndarray = np.array([True, True, True], dtype=bool)
tilted: bool = False
frametime: float = 0.0
iframetime: int = 0

boxb: np.ndarray = np.zeros((3, 2), dtype=np.float32)
cornerl: np.ndarray = np.zeros(3, dtype=np.float32)
cornerh: np.ndarray = np.zeros(3, dtype=np.float32)
box: np.ndarray = np.zeros(3, dtype=np.float32)
boxo2: np.ndarray = np.zeros(3, dtype=np.float32)
tilt_vec: np.ndarray = np.zeros(3, dtype=np.float32)
lbase: np.ndarray = np.zeros(3, dtype=np.float32)
lbaseo2: np.ndarray = np.zeros(3, dtype=np.float32)

basemat: np.ndarray = np.zeros((3, 3), dtype=np.float32)
ibasemat: np.ndarray = np.zeros((3, 3), dtype=np.float32)

natoms: int = 0
ntypes: int = 0
kread_vel: bool = False

frametime_0: float = 0.0
iframetime_0: int = 0
frametime_p: float = 0.0
iframetime_p: int = 0


# ---------------------------------------------------------------------------
# Allocation helpers
# ---------------------------------------------------------------------------

def alloc_frame() -> None:
    """Allocate or reuse per-atom frame arrays."""
    global xp, vxp, atomtype
    xp = realloc_r2d(xp, natoms, 3)
    if kread_vel:
        vxp = realloc_r2d(vxp, natoms, 3)
    atomtype = realloc_i1d(atomtype, natoms)


def dealloc_frame() -> None:
    global xp, vxp, atomtype
    xp = vxp = atomtype = None


def alloc_frame_0() -> None:
    global xp0
    xp0 = realloc_r2d(xp0, natoms, 3)


def dealloc_frame_0() -> None:
    global xp0
    xp0 = None


def alloc_frame_p() -> None:
    global xpp
    xpp = realloc_r2d(xpp, natoms, 3)


def dealloc_frame_p() -> None:
    global xpp
    xpp = None


# ---------------------------------------------------------------------------
# Vectorized PBC-aware arithmetic (works for (3,) or (..., 3) arrays)
# ---------------------------------------------------------------------------

def v_minus(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Return x1 - x2 with minimum-image PBC correction.

    Supports both single 3-D vectors and arbitrary (..., 3) arrays.
    Fixes the sign-preservation bug from the original src_python translation
    to match Fortran's `-SIGN(box - ABS(dx), dx)`.
    """
    a1 = np.asarray(x1, dtype=np.float32)
    a2 = np.asarray(x2, dtype=np.float32)

    if not tilted:
        dx = a1 - a2
        if np.any(pbc):
            # Minimum-image shift matching Fortran: if |dx| > box/2, subtract sign(dx)*box
            abs_dx = np.abs(dx)
            mask = (abs_dx > boxo2) & pbc
            if np.any(mask):
                shift = np.copysign(box, dx)
                dx = np.where(mask, dx - shift, dx)
        return dx.astype(np.float32, copy=False)

    # Triclinic box: transform to fractional coordinates, wrap, transform back
    dx_s = (a1 - a2) @ ibasemat
    if np.any(pbc):
        mask = (np.abs(dx_s) > 0.5) & pbc
        if np.any(mask):
            dx_s = np.where(mask, dx_s - np.copysign(np.float32(1.0), dx_s), dx_s)
    return (dx_s @ basemat).astype(np.float32, copy=False)


def av_minus(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Vectorized minimum-image difference for arrays x1[..., 3], x2[..., 3]."""
    a1 = np.asarray(x1, dtype=np.float32)
    a2 = np.asarray(x2, dtype=np.float32)
    if glb.debugmode and a1.shape[0] != a2.shape[0]:
        raise RuntimeError(f"av_minus: size mismatch {a1.shape[0]} != {a2.shape[0]}")
    return v_minus(a1, a2)


def v_proj(x1: np.ndarray) -> np.ndarray:
    """Project Cartesian vector(s) into scaled edge-vector coordinates."""
    arr = np.asarray(x1, dtype=np.float32)
    if not tilted:
        return arr.copy()
    return ((arr @ ibasemat) * lbase).astype(np.float32, copy=False)


def v_fold(x1: np.ndarray) -> np.ndarray:
    """Fold vector(s) back into the primary unit cell."""
    arr = np.asarray(x1, dtype=np.float32)
    if not tilted:
        shifted = arr - cornerl
        if np.any(pbc):
            folded = np.where(pbc, np.mod(shifted, box), shifted)
            return (folded + cornerl).astype(np.float32, copy=False)
        return arr.copy()

    x1s = arr @ ibasemat
    if np.any(pbc):
        x1s = np.where(pbc & (x1s < 0.0), x1s + 1.0, x1s)
        x1s = np.where(pbc & (x1s > 1.0), x1s - 1.0, x1s)
    return (x1s @ basemat).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Snapshot management
# ---------------------------------------------------------------------------

def keep_old_dump() -> None:
    """Copy current positions into xpp."""
    global frametime_p, iframetime_p
    alloc_frame_p()
    xpp[:] = xp
    frametime_p = frametime
    iframetime_p = iframetime


def keep_1st_dump() -> None:
    """Copy current positions into xp0."""
    global frametime_0, iframetime_0
    alloc_frame_0()
    xp0[:] = xp
    frametime_0 = frametime
    iframetime_0 = iframetime
