"""Interstitial and vacancy insertion using NumPy's PCG64 Generator."""

from __future__ import annotations

import sys
from typing import Optional

import numpy as np

from . import frame as fr
from . import frame_com as fc
from . import global_ as glb
from . import neighbors as nei
from .amir_f import minimal_distances
from .read_dump_lmps import prnt_dump_header

naddi: int = 0
naddv: int = 0
raddi: float = 0.0
cnt_max: float = 0.0
nreq_addi: int = 14


def _write_lammps_data_addiv(outfile_name: str, def_ids: np.ndarray, ndef_need: int) -> None:
    """Write LAMMPS data file for addiv with buffered output."""
    natoms = fr.natoms
    i0 = int(def_ids[0])
    v0 = int(def_ids[naddi]) if naddi < ndef_need else i0
    header = (
        f"# n_def={ndef_need} i "
        f"{fr.xp[i0, 0]:6.1f} {fr.xp[i0, 1]:6.1f} {fr.xp[i0, 2]:6.1f} v "
        f"{fr.xp[v0, 0]:6.1f} {fr.xp[v0, 1]:6.1f} {fr.xp[v0, 2]:6.1f}\n\n"
        f" {natoms:8d} atoms \n"
        f" {int(fr.atomtype.max()):3d} atom types\n"
        f" {fr.boxb[0, 0]:12.5f} {fr.boxb[0, 1]:12.5f}  xlo xhi \n"
        f" {fr.boxb[1, 0]:12.5f} {fr.boxb[1, 1]:12.5f}  ylo yhi \n"
        f" {fr.boxb[2, 0]:12.5f} {fr.boxb[2, 1]:12.5f}  zlo zhi \n\n"
        "Atoms\n\n"
    )
    xp = fr.xp
    atypes = fr.atomtype
    lines = [
        f"{i + 1:9d} {atypes[i]:9d} {xp[i, 0]:9.2f} {xp[i, 1]:9.2f} {xp[i, 2]:9.2f}\n"
        for i in range(natoms)
    ]
    with open(outfile_name, "w", encoding="utf-8", buffering=1 << 20) as f:
        f.write(header)
        f.writelines(lines)


def _write_ovito_marked_dump(outfile_name: str, def_ids: np.ndarray, ndef_need: int) -> None:
    """Write an OVITO-ready LAMMPS dump marking inserted atoms with distinct types and is_inserted flag."""
    natoms = fr.natoms
    base_type = int(fr.atomtype.max()) if natoms > 0 else 1
    vis_type = fr.atomtype.copy()
    is_inserted = np.zeros(natoms, dtype=np.int32)

    interstitial_ids = def_ids[:naddi]
    relocated_ids = def_ids[naddi:ndef_need]
    vis_type[interstitial_ids] = base_type + 1
    is_inserted[interstitial_ids] = 1
    vis_type[relocated_ids] = base_type + 2
    is_inserted[relocated_ids] = 2

    # Convert to Python lists once to avoid per-element NumPy scalar boxing during string formatting.
    types_list = vis_type.tolist()
    xs = fr.xp[:, 0].tolist()
    ys = fr.xp[:, 1].tolist()
    zs = fr.xp[:, 2].tolist()
    flags = is_inserted.tolist()

    lines = [
        f"{t} {i} {x:.2f} {y:.2f} {z:.2f} {flg}\n"
        for i, (t, x, y, z, flg) in enumerate(zip(types_list, xs, ys, zs, flags), start=1)
    ]
    with open(outfile_name, "w", encoding="utf-8", buffering=1 << 20) as f:
        prnt_dump_header(f, "is_inserted")
        f.writelines(lines)


def do_addiv(rng: Optional[np.random.Generator] = None) -> None:
    """Insert naddi interstitials and naddv vacancies and write addiv.dat."""
    if rng is None:
        rng = np.random.default_rng()

    ndef_need = naddi + naddv
    mask_t1 = fr.atomtype == 1
    avgcnt = float(fc.c_cnt[mask_t1].mean())
    cnt_crit = max((float(fc.c_cnt[mask_t1].max()) + avgcnt) / 2.0, cnt_max)

    qualifying = (fc.c_cnt >= cnt_crit) & mask_t1
    if glb.z_bool:
        abs_z = np.abs(fr.xp[:, 2])
        qualifying &= (abs_z >= 53.0) & (abs_z <= 63.0)

    candidates = np.flatnonzero(qualifying)
    if candidates.size <= 2 * ndef_need:
        print(f"not enough high cnt atoms, cnt_crit/avg={cnt_crit} / {avgcnt}", file=sys.stderr)
        raise RuntimeError("do_addiv: not enough high-CNT atoms")

    rdefmin2 = 40.0
    def_ids: list[int] = []
    chosen_coords = np.empty((ndef_need, 3), dtype=np.float32)

    shuffled = rng.permutation(candidates)
    for atom_id in shuffled:
        if len(def_ids) >= ndef_need:
            break
        pos = fr.xp[atom_id]
        if def_ids:
            diffs = fr.v_minus(pos[None, :], chosen_coords[: len(def_ids)])
            if np.any(np.sum(diffs * diffs, axis=1) < rdefmin2):
                continue
        if len(def_ids) < naddi:
            n_found, fnei, _ = nei.get_nneis(int(atom_id), nreq_addi)
            if n_found > 0 and np.any(fr.atomtype[fnei[:n_found]] != 1):
                continue
        chosen_coords[len(def_ids)] = pos
        def_ids.append(int(atom_id))

    if len(def_ids) != ndef_need:
        raise RuntimeError(
            f"do_addiv: non-converging defect placement ndef={len(def_ids)}, need={ndef_need}"
        )

    def_id_arr = np.array(def_ids, dtype=np.int32)
    for i in range(naddi):
        id_atom = int(def_id_arr[i])
        xyz_new, xyz_pre, _ = minimal_distances(0.001, id_atom, nreq_addi)
        fr.xp[id_atom] = xyz_new
        if glb.velocities and fr.vxp is not None:
            fr.vxp[id_atom] = 0.0
        if i + naddi < ndef_need:
            vacancy_id = int(def_id_arr[i + naddi])
            fr.xp[vacancy_id] = xyz_pre
            fr.atomtype[vacancy_id] = fr.atomtype[id_atom]
            if glb.velocities and fr.vxp is not None:
                fr.vxp[vacancy_id] = 0.0
        else:
            raise RuntimeError("do_addiv: nvac != ni not implemented yet")

    _write_lammps_data_addiv("addiv.dat", def_id_arr, ndef_need)
    print("done writing addiv file addiv.dat")
    _write_ovito_marked_dump("addiv_ovito.dump", def_id_arr, ndef_need)
    print("done writing OVITO marked file addiv_ovito.dump")
