"""Vectorized radial histogram (hdr) and cluster-centre finder."""

from __future__ import annotations

import numpy as np

from . import frame as fr
from . import frame_com as fc
from . import global_ as glb

sdr: np.ndarray = np.zeros(glb.maxntypes, dtype=np.float32)
sdrcm: np.ndarray = np.zeros(glb.maxntypes, dtype=np.float32)
nsdr: np.ndarray = np.zeros(glb.maxntypes, dtype=np.int32)
nsdrcm: np.ndarray = np.zeros(glb.maxntypes, dtype=np.int32)
x_cntr: np.ndarray = np.zeros(3, dtype=np.float32)
rvec: np.ndarray = np.zeros(3, dtype=np.float32)

hdr_v: np.ndarray | None = None
hdr_r: np.ndarray | None = None
hdr_n: np.ndarray | None = None

hdr_min: float = 0.0
hdr_d: float = 0.0
nin_hdr: int = 0
cntr_type: int = 0


def set_hdr() -> None:
    global hdr_v, hdr_r, hdr_n
    hdr_v = np.zeros((nin_hdr, fr.ntypes), dtype=np.float32)
    hdr_r = np.zeros(nin_hdr, dtype=np.float32)
    hdr_n = np.zeros((nin_hdr, fr.ntypes), dtype=np.float32)


def close_hdr() -> None:
    global hdr_v, hdr_r, hdr_n
    hdr_v = hdr_r = hdr_n = None


def get_hdr() -> None:
    """Allocate radial histogram buffers and compute bin indices (body stub matches Fortran)."""
    set_hdr()
    if fr.natoms == 0 or nin_hdr == 0 or hdr_d <= 0.0:
        return
    rv = fr.v_minus(fr.xp, x_cntr[None, :])
    rr = np.linalg.norm(rv, axis=1)
    _ = np.minimum(np.floor((rr - hdr_min) / hdr_d).astype(np.int32), nin_hdr - 1)


def get_hdr_cntr(cntr_mode: int, csize: np.ndarray, cval: np.ndarray) -> None:
    """Compute centre of the largest cluster of type cntr_type."""
    global x_cntr, cntr_type
    cntr_type = 1
    n = 0
    ninc = 0
    cid = -1
    x_cntr = np.zeros(3, dtype=np.float32)

    if cntr_mode == 1:
        mask = cval == cntr_type
        ninc = int(csize[mask].max()) if np.any(mask) else 0
        cid_arr = np.flatnonzero((csize == ninc) & mask)
        cid = int(cid_arr[0]) + 1 if cid_arr.size else -1
        members = np.flatnonzero(fc.clstr == cid)
        n = int(members.size)
        if n > 0:
            anchor = fr.xp[members[0]]
            offsets = fr.v_minus(fr.xp[members], anchor[None, :])
            x_cntr = (anchor + np.mean(offsets, axis=0)).astype(np.float32)

    if n == 0 or n != ninc:
        raise RuntimeError(f"ERR clstr cntr: {x_cntr}  n={n}  ninc={ninc}  cid={cid}")

    if glb.debugmode:
        print(f" largest cntr: {x_cntr}  n={n}")
