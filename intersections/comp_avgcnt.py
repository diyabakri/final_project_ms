"""Vectorized averaged CNT and double-averaged CNT variance."""

from __future__ import annotations

import numpy as np

from . import frame as fr
from . import frame_com as fc
from . import neighbors as nei
from .int_str import int2str
from .read_dump_lmps import prnt_dump_header


def calc_cnt() -> None:
    raise NotImplementedError("calc_cnt: not implemented yet")


def _average_over_neighbors(values: np.ndarray, nreq: int, cutoff: float, power: float) -> np.ndarray:
    """Power-mean of values over self + neighbors within cutoff."""
    natoms = fr.natoms
    vals64 = values.astype(np.float64, copy=False)

    if nei.neilist is not None and nei.neilist_r is not None and nreq <= fc.max_n_nei:
        nbrs = nei.neilist[:, :nreq]
        valid = nei.neilist_r[:, :nreq] < cutoff
        counts = 1.0 + np.sum(valid, axis=1)
        if power == 1.0:
            total = vals64 + np.sum(np.where(valid, vals64[nbrs], 0.0), axis=1)
            return (total / counts).astype(np.float32)
        powered = np.power(vals64, power)
        total = powered + np.sum(np.where(valid, powered[nbrs], 0.0), axis=1)
        return np.power(total / counts, 1.0 / power).astype(np.float32)

    out = np.empty(natoms, dtype=np.float32)
    for i in range(natoms):
        n_found, fnei, fnr = nei.get_nneis(i, nreq)
        valid = fnr[:n_found] < cutoff
        nbrs = fnei[:n_found][valid]
        nnow = 1 + nbrs.size
        if power == 1.0:
            total = float(vals64[i]) + float(np.sum(vals64[nbrs]))
            out[i] = total / nnow
        else:
            total = float(vals64[i] ** power) + float(np.sum(np.power(vals64[nbrs], power)))
            out[i] = (total / nnow) ** (1.0 / power)
    return out


def calc_avgcnt() -> None:
    """Compute averaged CNT (a_cnt) and double-averaged CNT (a_cntv)."""
    p = float(fc.kapower)
    fc.a_cnt[:] = _average_over_neighbors(fc.c_cnt, fc.nreq_acnt, fc.rc_avgcnt, p)
    fc.a_cntv[:] = _average_over_neighbors(fc.a_cnt, fc.nreq_acnt, fc.rc_avgcnt, p)


def prnt_avgcnt() -> None:
    outfile_name = f"acnt.{int2str(fr.iframetime)}.dmo"
    xp = fr.xp
    atypes = fr.atomtype
    c_cnt = fc.c_cnt
    a_cnt = fc.a_cnt
    a_cntv = fc.a_cntv
    lines = [
        f"{atypes[i]:3d} {i + 1:8d} {xp[i, 0]:10.3f} {xp[i, 1]:10.3f} {xp[i, 2]:10.3f} "
        f"{c_cnt[i]:7.2f} {a_cnt[i]:7.2f} {a_cntv[i]:7.2f}\n"
        for i in range(fr.natoms)
    ]
    with open(outfile_name, "w", encoding="utf-8", buffering=1 << 20) as f:
        prnt_dump_header(f, " c_cnt a_cnt a_cntv")
        f.writelines(lines)
