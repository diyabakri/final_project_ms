"""Carbon/type-2 cluster insertion using NumPy's PCG64 Generator."""

from __future__ import annotations

import sys
from typing import Optional

import numpy as np

from . import frame as fr
from . import frame_com as fc
from . import global_ as glb
from . import neighbors as nei

naddc: int = 0
ninc: int = 0
raddc: float = 0.0
cnt_max: float = 0.0
key_gb: bool = False
nreq_addc: int = 24


def _write_lammps_data_addc(outfile_name: str, nc_need: int) -> None:
    """Write LAMMPS data file (atoms + velocities) with buffered formatting."""
    natoms = fr.natoms
    header = (
        f"# c_cluster formation n_def={nc_need:8d}\n\n"
        f" {natoms:8d} atoms \n"
        f" {int(fr.atomtype.max()):3d} atom types\n"
        f" {fr.boxb[0, 0]:12.5f} {fr.boxb[0, 1]:12.5f}  xlo xhi \n"
        f" {fr.boxb[1, 0]:12.5f} {fr.boxb[1, 1]:12.5f}  ylo yhi \n"
        f" {fr.boxb[2, 0]:12.5f} {fr.boxb[2, 1]:12.5f}  zlo zhi \n\n"
        "Atoms\n\n"
    )
    xp = fr.xp
    atypes = fr.atomtype
    atom_lines = [
        f"{i + 1:9d} {atypes[i]:9d} {xp[i, 0]:9.2f} {xp[i, 1]:9.2f} {xp[i, 2]:9.2f}\n"
        for i in range(natoms)
    ]
    with open(outfile_name, "w", encoding="utf-8", buffering=1 << 20) as f:
        f.write(header)
        f.writelines(atom_lines)
        if fr.vxp is not None:
            vxp = fr.vxp
            f.write("\nVelocities\n\n")
            vel_lines = [
                f" {i + 1:9d} {vxp[i, 0]:14.5g} {vxp[i, 1]:14.5g} {vxp[i, 2]:14.5g}\n"
                for i in range(natoms)
            ]
            f.writelines(vel_lines)


def do_addc(rng: Optional[np.random.Generator] = None) -> None:
    """Insert naddc clusters of ninc atoms into the frame and write addc.dat."""
    if rng is None:
        rng = np.random.default_rng()

    nc_need = naddc
    mask_t1 = fr.atomtype == 1
    avgcnt = float(fc.c_cnt[mask_t1].mean())

    if not key_gb:
        cnt_crit = min(avgcnt, cnt_max)
        candidates = np.flatnonzero((fc.c_cnt <= cnt_crit) & mask_t1)
    else:
        cnt_crit = max((float(fc.c_cnt[mask_t1].max()) + avgcnt) / 2.0, cnt_max)
        candidates = np.flatnonzero((fc.c_cnt >= cnt_crit) & mask_t1)

    if candidates.size <= 2 * nc_need:
        print(f"not enough qualifying atoms, cnt_crit/avg={cnt_crit} / {avgcnt}", file=sys.stderr)
        raise RuntimeError("do_addc: not enough qualifying atoms")

    rdefmin2 = max(25.0, ((ninc * 12.0) ** 0.3333 * 2.0) ** 2.0)
    def_ids: list[int] = []
    chosen_coords = np.empty((nc_need, 3), dtype=np.float32)

    # Shuffle candidate indices once: O(1) per trial instead of O(natoms) scan
    shuffled = rng.permutation(candidates)
    for atom_id in shuffled:
        if len(def_ids) >= nc_need:
            break
        pos = fr.xp[atom_id]
        if def_ids:
            diffs = fr.v_minus(pos[None, :], chosen_coords[: len(def_ids)])
            if np.any(np.sum(diffs * diffs, axis=1) < rdefmin2):
                continue
        chosen_coords[len(def_ids)] = pos
        def_ids.append(int(atom_id))

    if len(def_ids) != nc_need:
        raise RuntimeError(f"do_addc: non-converging def={len(def_ids)}, need={nc_need}")

    for atom_id in def_ids:
        fr.atomtype[atom_id] = 2
        n_found, fnei, _ = nei.get_nneis(atom_id, nreq_addc)
        n_mark = min(ninc - 1, max(0, n_found - 1))
        if n_mark > 0:
            fr.atomtype[fnei[:n_mark]] = 2
        if glb.debugmode:
            print(f"c: {fr.xp[atom_id, 0]:10.2f} {fr.xp[atom_id, 1]:10.2f} {fr.xp[atom_id, 2]:10.2f}")

    _write_lammps_data_addc("addc.dat", nc_need)
    print("done writing addc file addc.dat")
