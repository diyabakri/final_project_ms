"""Vectorized Steinhardt bond-orientational order parameters q_l and w_l."""

from __future__ import annotations

from functools import lru_cache
import math

import numpy as np

from . import comp_ql_com as cqc
from . import frame as fr
from . import global_ as glb
from . import neighbors as nei
from .int_str import int2str
from .read_dump_lmps import prnt_dump_header
from .spherical_harmonics import y_lm_batch
from .v3d import xyz2pol_batch
from .wigner import THREEJ

_CHUNK_SIZE: int = 4096


@lru_cache(maxsize=16)
def _wigner3j_triplets(l: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute non-zero (m1+l, m2+l, m3+l, THREEJ) entries for order l."""
    m1_list, m2_list, m3_list, val_list = [], [], [], []
    for m1 in range(-l, l + 1):
        for m2 in range(-l, l + 1):
            m3 = -(m1 + m2)
            if -l <= m3 <= l:
                val = THREEJ(2 * l, 2 * l, 2 * l, 2 * m1, 2 * m2, 2 * m3)
                if val != 0.0:
                    m1_list.append(m1 + l)
                    m2_list.append(m2 + l)
                    m3_list.append(m3 + l)
                    val_list.append(val)
    return (
        np.array(m1_list, dtype=np.int32),
        np.array(m2_list, dtype=np.int32),
        np.array(m3_list, dtype=np.int32),
        np.array(val_list, dtype=np.float64),
    )


def _compute_chunk_ql(
    atom_indices: np.ndarray,
    ncalc: int,
    ql_req: int,
    wl_req: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized q_l and w_l over a chunk of atoms."""
    n_chunk = atom_indices.size
    out_ql = np.zeros((n_chunk, ql_req), dtype=np.float64)
    out_wl = np.zeros((n_chunk, wl_req), dtype=np.float64) if cqc.kcalc_wl and wl_req > 0 else np.zeros((n_chunk, 0), dtype=np.float64)

    nbrs = nei.neilist[atom_indices, :ncalc]
    if nei.neilist_count is not None:
        nzaviot = np.minimum(nei.neilist_count[atom_indices], ncalc)
        valid = np.arange(ncalc)[None, :] < nzaviot[:, None]
    else:
        valid = nbrs > 0
        nzaviot = np.sum(valid, axis=1)

    active = nzaviot > 3
    if not np.any(active):
        return out_ql.astype(np.float32), out_wl.astype(np.float32)

    act_idx = np.flatnonzero(active)
    act_atoms = atom_indices[act_idx]
    act_nbrs = nbrs[act_idx]
    act_valid = valid[act_idx]

    dxi = fr.v_minus(fr.xp[act_atoms, None, :], fr.xp[act_nbrs])  # (A, ncalc, 3)
    _, theta, phi = xyz2pol_batch(dxi)

    inv_ncalc = 1.0 / float(ncalc)
    for l in range(1, ql_req + 1):
        qlm_abs = np.empty((act_idx.size, 2 * l + 1), dtype=np.float64)
        for m in range(-l, l + 1):
            ylm = y_lm_batch(l, m, theta, phi)
            sy_lm = np.sum(np.where(act_valid, ylm, 0.0 + 0.0j), axis=1)
            qlm_abs[:, m + l] = np.abs(sy_lm) * inv_ncalc

        q_sq_sum = np.sum(qlm_abs * qlm_abs, axis=1)
        out_ql[act_idx, l - 1] = np.sqrt(q_sq_sum * (4.0 * glb.pi / (2.0 * l + 1.0)))

        if cqc.kcalc_wl and l <= wl_req:
            m1_i, m2_i, m3_i, w_vals = _wigner3j_triplets(l)
            if w_vals.size:
                prod = qlm_abs[:, m1_i] * qlm_abs[:, m2_i] * qlm_abs[:, m3_i]
                out_wl[act_idx, l - 1] = prod @ w_vals

    return out_ql.astype(np.float32), out_wl.astype(np.float32)


def get_ql() -> None:
    """Compute q_l and w_l for all atoms in vectorized chunks."""
    natoms = fr.natoms
    ncalc = cqc.nreq_ql
    ql_req = cqc.ql_req
    wl_req = cqc.wl_req

    for start in range(0, natoms, _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, natoms)
        idx = np.arange(start, end, dtype=np.int32)
        chunk_ql, chunk_wl = _compute_chunk_ql(idx, ncalc, ql_req, wl_req)
        if cqc.kcalc_ql and cqc.ql is not None:
            cqc.ql[start:end, :ql_req] = chunk_ql
        if cqc.kcalc_wl and cqc.wl is not None and wl_req > 0:
            cqc.wl[start:end, :wl_req] = chunk_wl


def calc_ql(i_atom: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute q_l and w_l for a single atom (API compatibility)."""
    my_ql = np.zeros(cqc.ql_lmax, dtype=np.float32)
    my_wl = np.zeros(cqc.ql_lmax, dtype=np.float32)
    c_ql, c_wl = _compute_chunk_ql(np.array([i_atom], dtype=np.int32), cqc.nreq_ql, cqc.ql_req, cqc.wl_req)
    my_ql[: cqc.ql_req] = c_ql[0]
    if cqc.kcalc_wl and cqc.wl_req > 0:
        my_wl[: cqc.wl_req] = c_wl[0]
    return my_ql, my_wl


def pre_calc_ql(nround: int) -> None:
    cqc.alloc_comp_ql(fr.natoms)


def prnt_ql() -> None:
    outfile_name = f"wql.{int2str(fr.iframetime)}.dmo"
    flag_q = cqc.kcalc_ql and cqc.ql_req > 0
    flag_w = cqc.kcalc_wl and cqc.wl_req > 0
    add_header = ""
    if flag_q:
        add_header += f" ql{cqc.ql_req}"
    if flag_w:
        add_header += f" wl{cqc.wl_req}"

    xp = fr.xp
    atypes = fr.atomtype
    if flag_q and flag_w:
        ql_col = cqc.ql[:, cqc.ql_req - 1]
        wl_col = cqc.wl[:, cqc.wl_req - 1]
        lines = [
            f"{atypes[i]:3d} {i + 1:8d} {xp[i, 0]:10.3f} {xp[i, 1]:10.3f} {xp[i, 2]:10.3f} "
            f"{ql_col[i]:10.3f} {wl_col[i]:10.3f}\n"
            for i in range(fr.natoms)
        ]
    elif flag_q:
        ql_col = cqc.ql[:, cqc.ql_req - 1]
        lines = [
            f"{atypes[i]:3d} {i + 1:8d} {xp[i, 0]:10.3f} {xp[i, 1]:10.3f} {xp[i, 2]:10.3f} "
            f"{ql_col[i]:10.3f}\n"
            for i in range(fr.natoms)
        ]
    else:
        lines = [
            f"{atypes[i]:3d} {i + 1:8d} {xp[i, 0]:10.3f} {xp[i, 1]:10.3f} {xp[i, 2]:10.3f}\n"
            for i in range(fr.natoms)
        ]

    with open(outfile_name, "w", encoding="utf-8", buffering=1 << 20) as f:
        prnt_dump_header(f, add_header)
        f.writelines(lines)
