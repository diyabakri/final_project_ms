"""Vectorized per-atom and center-of-mass-corrected displacement calculation."""

from __future__ import annotations

import math
from typing import TextIO

import numpy as np

from . import comp_dr_com as cdc
from . import frame as fr
from . import frame_com as fc
from . import global_ as glb
from . import neighbors as nei
from .int_str import int2str
from .read_dump_lmps import prnt_dump_header

sdr: np.ndarray = np.zeros(glb.maxntypes, dtype=np.float32)
sdrcm: np.ndarray = np.zeros(glb.maxntypes, dtype=np.float32)
nsdr: np.ndarray = np.zeros(glb.maxntypes, dtype=np.int32)
nsdrcm: np.ndarray = np.zeros(glb.maxntypes, dtype=np.int32)

_dd_file: TextIO | None = None
_CHUNK_SIZE: int = 8192


def pre_calc_dr(nround: int) -> None:
    """Save pre-step snapshots for displacement calculations."""
    global _dd_file
    if glb.debugmode:
        print(f"round={nround}")
    if nround == 2:
        if _dd_file is not None and not _dd_file.closed:
            _dd_file.close()
        _dd_file = open("dd.txt", "w", encoding="utf-8")
        cdc.alloc_comp_dr(fr.natoms)
        nei.keep_nlist(keep_1st=True, keep_p=True)
        fr.keep_1st_dump()
        fr.keep_old_dump()
    elif nround > 2:
        nei.keep_nlist(keep_1st=False, keep_p=True)
        fr.keep_old_dump()


def calc_dr() -> None:
    """Compute per-atom displacements and CM-corrected displacements in vectorized chunks."""
    nreq = fc.max_n_nei
    dr_min2 = float(cdc.dr_min ** 2)

    sdr.fill(0.0)
    sdrcm.fill(0.0)
    nsdr.fill(0)
    nsdrcm.fill(0)

    # Simple displacements
    cdc.dxp[:] = fr.av_minus(fr.xp, fr.xpp)
    drp_sq = np.sum(cdc.dxp * cdc.dxp, axis=1)
    cdc.drp[:] = np.sqrt(drp_sq)

    for itype in range(1, fr.ntypes + 1):
        mask = (fr.atomtype == itype) & (drp_sq > dr_min2)
        nsdr[itype - 1] = int(np.sum(mask))
        sdr[itype - 1] = float(np.sum(drp_sq[mask]))

    # CM-corrected displacements processed in memory-bounded chunks
    natoms = fr.natoms
    nbrs_all = nei.neilist
    counts_all = nei.neilist_count

    for start in range(0, natoms, _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, natoms)
        chunk_nbrs = nbrs_all[start:end, :nreq]
        if counts_all is not None:
            col_idx = np.arange(nreq)[None, :]
            valid = col_idx < counts_all[start:end, None]
        else:
            valid = chunk_nbrs > 0

        xi = fr.xp[start:end, None, :]
        xppi = fr.xpp[start:end, None, :]
        xj = fr.xp[chunk_nbrs]
        xppj = fr.xpp[chunk_nbrs]

        diff_now = fr.v_minus(xj, xi)
        diff_prev = fr.v_minus(xppj, xppi)
        delta = np.where(valid[:, :, None], diff_now - diff_prev, 0.0)

        ij = np.sum(valid, axis=1)
        safe_ij = np.maximum(ij, 1)[:, None].astype(np.float32)
        cm = np.where(ij[:, None] > 0, np.sum(delta, axis=1) / safe_ij, 0.0)
        cdc.dxp_cm[start:end] = cm.astype(np.float32)

    drcm2 = np.sum(cdc.dxp_cm * cdc.dxp_cm, axis=1)
    cdc.drp_cm[:] = np.sqrt(drcm2)

    for itype in range(1, fr.ntypes + 1):
        mask = (fr.atomtype == itype) & (drcm2 > dr_min2)
        nsdrcm[itype - 1] = int(np.sum(mask))
        sdrcm[itype - 1] = float(np.sum(drcm2[mask]))

    for itype in range(fr.ntypes):
        sdrcm[itype] = math.sqrt(float(sdrcm[itype])) / nsdrcm[itype] if nsdrcm[itype] > 1 else 0.0
        sdr[itype] = math.sqrt(float(sdr[itype])) / nsdr[itype] if nsdr[itype] > 1 else 0.0


def prnt_dr() -> None:
    """Write displacement summary table and per-atom dump file."""
    with open("dr.tbl", "w", encoding="utf-8") as f:
        row = (
            f"{fr.frametime:15.6f} {fr.frametime - fr.frametime_p:15.6f}"
            + "".join(
                f" {nsdr[i]:6d} {sdr[i]:10.4f} {nsdrcm[i]:6d} {sdrcm[i]:10.4f}"
                for i in range(fr.ntypes)
            )
            + "\n"
        )
        f.write(row)

    outfile_name = f"dr.{int2str(fr.iframetime)}.dmo"
    xp = fr.xp
    atypes = fr.atomtype
    dxp = cdc.dxp
    drp = cdc.drp
    dxp_cm = cdc.dxp_cm
    drp_cm = cdc.drp_cm
    lines = [
        f"{atypes[i]:3d} {i + 1:8d} "
        f"{xp[i, 0]:10.3f} {xp[i, 1]:10.3f} {xp[i, 2]:10.3f} "
        f"{dxp[i, 0]:10.3f} {dxp[i, 1]:10.3f} {dxp[i, 2]:10.3f} "
        f"{drp[i]:10.3f} "
        f"{dxp_cm[i, 0]:10.3f} {dxp_cm[i, 1]:10.3f} {dxp_cm[i, 2]:10.3f} "
        f"{drp_cm[i]:10.3f}\n"
        for i in range(fr.natoms)
    ]
    with open(outfile_name, "w", encoding="utf-8", buffering=1 << 20) as f:
        prnt_dump_header(f, " dxp_x dxp_y dxp_z drp dxp_cm_x dxp_cm_y dxp_cm_z drcm ")
        f.writelines(lines)
