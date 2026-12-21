"""Vectorized concentric-shell mixing profile."""

from __future__ import annotations

import numpy as np

from . import frame as fr
from .int_str import int2str

maxmax_prof: int = 100
key_calc_mix_prof: bool = False
prof_type: int = 0
prof_dr: float = 0.0

nmax_prof: int = 0
prof_a: np.ndarray = np.zeros(maxmax_prof, dtype=np.int32)
prof_na: np.ndarray = np.zeros(maxmax_prof, dtype=np.int32)


def calc_mix_prof() -> None:
    """Compute concentric radial counts for prof_type vs non-prof_type atoms."""
    global nmax_prof

    is_target = fr.atomtype == prof_type
    n_of_type = int(np.sum(is_target))
    if n_of_type == 0:
        raise RuntimeError(f"calc_mix_prof: no atoms of type {prof_type}")

    cntr_prof = np.mean(fr.xp[is_target].astype(np.float64), axis=0).astype(np.float32)
    nmax_prof = min(int(float(fr.boxo2.max()) / prof_dr) + 1, maxmax_prof)

    cvec = fr.v_minus(fr.xp, cntr_prof[None, :])
    rij = np.linalg.norm(cvec, axis=1)
    bins = np.minimum(np.floor(rij / prof_dr).astype(np.int32), nmax_prof - 1)
    bins = np.maximum(bins, 0)

    prof_a.fill(0)
    prof_na.fill(0)
    prof_a[:nmax_prof] = np.bincount(bins[is_target], minlength=nmax_prof)[:nmax_prof]
    prof_na[:nmax_prof] = np.bincount(bins[~is_target], minlength=nmax_prof)[:nmax_prof]


def prnt_mix_prof() -> None:
    outfile_name = f"prof.{int2str(fr.iframetime)}.txt"
    lines = [
        f"{prof_dr * float(i + 1):10.2f} {prof_a[i]:8d} {prof_na[i]:8d}\n"
        for i in range(nmax_prof)
    ]
    with open(outfile_name, "w", encoding="utf-8") as f:
        f.writelines(lines)
