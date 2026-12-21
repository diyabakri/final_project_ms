"""Vectorized neighbor-relative displacement (drn) statistics."""

from __future__ import annotations

import numpy as np

from . import comp_dr_com as cdc
from . import frame as fr
from . import frame_com as fc
from . import global_ as glb
from . import neighbors as nei

kcalc_drn: bool = False
drn_min: float = 0.0

sdrn: np.ndarray = np.zeros((glb.maxntypes, glb.maxntypes), dtype=np.float32)
sdrntp: np.ndarray = np.zeros((glb.maxntypes, glb.maxntypes), dtype=np.float32)
nsdrn: np.ndarray = np.zeros((glb.maxntypes, glb.maxntypes), dtype=np.int32)
nsdrntp: np.ndarray = np.zeros((glb.maxntypes, glb.maxntypes), dtype=np.int32)

_CHUNK_SIZE: int = 8192


def calc_drn() -> None:
    """Compute neighbor-relative displacement statistics by atom-type pair."""
    nreq = 10
    if nreq > fc.max_n_nei:
        raise RuntimeError(f"asking for too many neis in comp_drn nreq={nreq}")

    drn_min2 = float(drn_min ** 2)
    sdrn.fill(0.0)
    nsdrn.fill(0)
    sdrntp.fill(0.0)
    nsdrntp.fill(0)

    if cdc.dxp is None:
        print("WARNING possibly no dxp – maybe did not do dr calc")
        return

    natoms = fr.natoms
    nbrs_all = nei.neilist
    counts_all = nei.neilist_count

    for start in range(0, natoms, _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, natoms)
        chunk_nbrs = nbrs_all[start:end, :nreq]
        if counts_all is not None:
            valid = np.arange(nreq)[None, :] < counts_all[start:end, None]
        else:
            valid = chunk_nbrs > 0

        it = (fr.atomtype[start:end] - 1).astype(np.int32)  # (C,)
        jt = (fr.atomtype[chunk_nbrs] - 1).astype(np.int32)  # (C, nreq)

        tvec = fr.v_minus(cdc.dxp[start:end, None, :], cdc.dxp[chunk_nbrs])
        rtvec2 = np.sum(tvec * tvec, axis=2)  # (C, nreq)

        it_exp = np.broadcast_to(it[:, None], jt.shape)
        it1 = np.minimum(it_exp, jt)
        jt1 = np.maximum(it_exp, jt)

        gt_min = valid & (rtvec2 > drn_min2)
        np.add.at(sdrn, (it1[gt_min], jt1[gt_min]), rtvec2[gt_min])
        np.add.at(nsdrn, (it1[valid], jt1[valid]), 1)

        # Purity grouping
        psumtj = np.where(valid, jt, 0)
        dsumij = np.where(gt_min, rtvec2, 0.0)
        count_same = np.sum(psumtj == it[:, None], axis=1)
        row_dsum = np.sum(dsumij, axis=1)
        row_pos = np.sum(psumtj > 0, axis=1)

        mixed = count_same < (nreq - 1)
        m_it1 = np.where(mixed, np.minimum(it, np.minimum(psumtj[:, 0], psumtj[:, 1])), it)
        m_jt1 = np.where(mixed, np.maximum(it, np.maximum(psumtj[:, 0], psumtj[:, 1])), it)
        np.add.at(sdrntp, (m_it1, m_jt1), row_dsum)
        np.add.at(nsdrntp, (m_it1, m_jt1), row_pos)

    mask = nsdrn > 1
    sdrn[mask] = sdrn[mask] / nsdrn[mask].astype(np.float32)
    sdrn[~mask] = 0.0


def prnt_drn() -> None:
    ntypes = fr.ntypes
    with open("drn.tbl", "w", encoding="utf-8") as f1, open("drnt.tbl", "w", encoding="utf-8") as f2:
        p1 = [f"{fr.frametime:12.5e} {fr.frametime - fr.frametime_p:12.5e}"]
        p2 = [f"{fr.frametime:12.5e} {fr.frametime - fr.frametime_p:12.5e}"]
        for i in range(ntypes):
            for j in range(i, ntypes):
                p1.append(f" {nsdrn[i, j]:10d} {sdrn[i, j]:9.3g}")
                p2.append(f" {nsdrntp[i, j]:10d} {sdrntp[i, j]:9.3g}")
        f1.write(" ".join(p1) + "\n")
        f2.write(" ".join(p2) + "\n")
