"""Vectorized averaged Common Neighbor Analysis (avg-CNA)."""

from __future__ import annotations

import numpy as np

from . import frame as fr
from . import frame_com as fc
from . import neighbors as nei
from .int_str import int2str
from .read_dump_lmps import prnt_dump_header

mincna: int = 0
maxcna: int = 5


def calc_cna() -> None:
    raise NotImplementedError("calc_cna: not implemented yet")


def calc_avgcna() -> None:
    """Vectorized majority-vote CNA averaging over neighbors within rc_avgcna."""
    nreq = 12
    natoms = fr.natoms
    nbins = maxcna - mincna + 1

    if nei.neilist is not None and nei.neilist_r is not None and nreq <= fc.max_n_nei:
        nbrs = nei.neilist[:, :nreq]
        dists = nei.neilist_r[:, :nreq]
        valid = dists < fc.rc_avgcna
        nbr_cna = np.clip(fc.c_cna[nbrs], mincna, maxcna) - mincna

        votes = np.zeros((natoms, nbins), dtype=np.int32)
        for b in range(nbins):
            votes[:, b] = np.sum(valid & (nbr_cna == b), axis=1)

        majority = np.argmax(votes, axis=1) + mincna
        fc.a_cna[:] = np.where(majority == fc.c_cna, majority, 0).astype(np.int32)
        return

    # Fallback when prebuilt neighbor list is unavailable
    for i in range(natoms):
        n_found, fnei, fnr = nei.get_nneis(i, nreq)
        valid = fnr[:n_found] < fc.rc_avgcna
        if np.any(valid):
            vals = np.clip(fc.c_cna[fnei[:n_found][valid]], mincna, maxcna) - mincna
            k = int(np.argmax(np.bincount(vals, minlength=nbins))) + mincna
        else:
            k = mincna
        fc.a_cna[i] = k if k == fc.c_cna[i] else 0


def prnt_avgcna() -> None:
    outfile_name = f"acna.{int2str(fr.iframetime)}.dmo"
    xp = fr.xp
    atypes = fr.atomtype
    c_cna = fc.c_cna
    a_cna = fc.a_cna
    lines = [
        f"{atypes[i]:3d} {i + 1:8d} {xp[i, 0]:10.3f} {xp[i, 1]:10.3f} {xp[i, 2]:10.3f} "
        f"{c_cna[i]:3d} {a_cna[i]:3d}\n"
        for i in range(fr.natoms)
    ]
    with open(outfile_name, "w", encoding="utf-8", buffering=1 << 20) as f:
        prnt_dump_header(f, " c_cna a_cna ")
        f.writelines(lines)
