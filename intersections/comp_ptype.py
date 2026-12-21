"""Vectorized local concentration (p_type) of a target atom type."""

from __future__ import annotations

import numpy as np

from . import frame as fr
from . import frame_com as fc
from . import neighbors as nei
from .int_str import int2str
from .read_dump_lmps import prnt_dump_header

nreq_ptype: int = 18


def calc_ptype() -> None:
    """Compute fraction of neighbors matching fc.p_type_target."""
    natoms = fr.natoms
    target = fc.p_type_target
    is_target = fr.atomtype == target

    if nei.neilist is not None and nei.neilist_r is not None and nreq_ptype <= fc.max_n_nei:
        nbrs = nei.neilist[:, :nreq_ptype]
        n_found = np.minimum(nei.neilist_count, nreq_ptype)
        valid = nei.neilist_r[:, :nreq_ptype] < fc.rc_ptype
        nok = is_target.astype(np.int32) + np.sum(valid & is_target[nbrs], axis=1)
        fc.p_type[:] = np.where(n_found > 0, nok / (n_found + 1.0), 0.0).astype(np.float32)
        return

    for i in range(natoms):
        n_found, fnei, fnr = nei.get_nneis(i, nreq_ptype)
        if n_found == 0:
            fc.p_type[i] = 0.0
            continue
        valid = fnr[:n_found] < fc.rc_ptype
        nok = int(is_target[i]) + int(np.sum(is_target[fnei[:n_found][valid]]))
        fc.p_type[i] = float(nok) / float(n_found + 1)


def prnt_ptype() -> None:
    outfile_name = f"ptype.{int2str(fr.iframetime)}.dmo"
    xp = fr.xp
    atypes = fr.atomtype
    p_type = fc.p_type
    lines = [
        f"{atypes[i]:3d} {i + 1:8d} {xp[i, 0]:10.3f} {xp[i, 1]:10.3f} {xp[i, 2]:10.3f} "
        f"{p_type[i]:10.3f}\n"
        for i in range(fr.natoms)
    ]
    with open(outfile_name, "w", encoding="utf-8", buffering=1 << 20) as f:
        prnt_dump_header(f, " p_type ")
        f.writelines(lines)
