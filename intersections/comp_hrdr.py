"""Vectorized batched heterogeneous radial displacement histogram."""

from __future__ import annotations

import math
import sys
from typing import Optional

import numpy as np

from . import comp_dr_com as cdc
from . import frame as fr
from .int_str import int2str

hrdr_d: float = 2.0
nin_hrdr: int = 0
nhrdr_seek: int = 100_000_000
nfiltr: int = 0
r_hrdr_min: float = 0.0
r_hrdr_max: float = 0.0
key_hrdr_fltr: int = 0
nconv_min: int = 1000

hrdr: np.ndarray | None = None
hrdr_n: np.ndarray | None = None
id_filtr: np.ndarray | None = None

_BATCH_SIZE: int = 65_536


def set_hrdr() -> None:
    global hrdr, hrdr_n
    hrdr = np.zeros((nin_hrdr, fr.ntypes, fr.ntypes), dtype=np.float32)
    hrdr_n = np.zeros((nin_hrdr, fr.ntypes, fr.ntypes), dtype=np.float32)


def close_hrdr() -> None:
    global hrdr, hrdr_n, id_filtr
    hrdr = hrdr_n = id_filtr = None


def no_filtr() -> None:
    """Include all atoms in the sampling pool."""
    global id_filtr, nfiltr
    id_filtr = np.arange(fr.natoms, dtype=np.int32)
    nfiltr = fr.natoms


def rcntr_filtr() -> None:
    """Filter atoms to radial shell (r_hrdr_min, r_hrdr_max) via vectorized mask."""
    global id_filtr, nfiltr
    r2 = np.sum(fr.xp.astype(np.float64) ** 2, axis=1)
    r2min = r_hrdr_min ** 2
    r2max = r_hrdr_max ** 2
    id_filtr = np.flatnonzero((r2 > r2min) & (r2 < r2max)).astype(np.int32)
    nfiltr = int(id_filtr.size)
    print(
        f"done set filtr {nfiltr} atoms found between {math.sqrt(r2min):.2f} and {math.sqrt(r2max):.2f}",
        file=sys.stderr,
    )


def get_hrdr(rng: Optional[np.random.Generator] = None) -> None:
    """Sample atom pairs in vectorized batches using NumPy Generator."""
    set_hrdr()
    if nfiltr == 0 or nin_hrdr == 0:
        return
    if rng is None:
        rng = np.random.default_rng()

    nn = 0
    inv_d = 1.0 / float(hrdr_d)
    hrdr_acc = np.zeros((nin_hrdr, fr.ntypes, fr.ntypes), dtype=np.float64)
    hrdr_cnt = np.zeros((nin_hrdr, fr.ntypes, fr.ntypes), dtype=np.int64)

    while nn < nhrdr_seek:
        batch = min(_BATCH_SIZE, max(1, nhrdr_seek - nn))
        pair_idx = rng.integers(0, nfiltr, size=(batch, 2))
        i_ids = id_filtr[pair_idx[:, 0]]
        j_ids = id_filtr[pair_idx[:, 1]]

        dxij = fr.v_minus(cdc.dxp[i_ids], cdc.dxp[j_ids])
        drij2 = np.sum(dxij * dxij, axis=1)
        xij = fr.v_minus(fr.xp[i_ids], fr.xp[j_ids]) + np.float32(0.5) * dxij
        rij = np.linalg.norm(xij, axis=1)

        bins = np.floor(rij * inv_d).astype(np.int64)
        valid = (bins >= 0) & (bins < nin_hrdr)
        if np.any(valid):
            vb = bins[valid]
            t1 = fr.atomtype[i_ids[valid]] - 1
            t2 = fr.atomtype[j_ids[valid]] - 1
            at1 = np.minimum(t1, t2)
            at2 = np.maximum(t1, t2)
            np.add.at(hrdr_acc, (vb, at1, at2), drij2[valid])
            np.add.at(hrdr_cnt, (vb, at1, at2), 1)
            nn += int(vb.size)
        else:
            # Guard against infinite loop if all pairs exceed nin_hrdr * hrdr_d
            nn += batch

        if hrdr_cnt.min() > nconv_min:
            print(f"converged early at {nn}")
            break

    hrdr_n[:] = hrdr_cnt.astype(np.float32)
    mask = hrdr_cnt > 0
    hrdr[mask] = (hrdr_acc[mask] / hrdr_cnt[mask]).astype(np.float32)


def prnt_hrdr() -> None:
    outfile_name = f"hrdr.{int2str(fr.iframetime)}.txt"
    lines = []
    for i in range(nin_hrdr):
        parts = [f"{(i + 0.5) * hrdr_d:12.5g}"]
        for k in range(fr.ntypes):
            for j in range(fr.ntypes):
                parts.append(f" {hrdr[i, j, k]:12.5g} {hrdr_n[i, j, k]:12.5g}")
        lines.append("".join(parts) + "\n")
    with open(outfile_name, "w", encoding="utf-8") as f:
        f.writelines(lines)
    close_hrdr()
