"""Optimized iterative cluster/grain identification and vectorized statistics."""

from __future__ import annotations

from collections import Counter, deque
import math
import sys

import numpy as np

from . import cluster_com as ccm
from . import comp_dr_com as cdc
from . import frame as fr
from . import frame_com as fc
from . import global_ as glb
from . import neighbors as nei
from .eigen3x3 import get_eigen3x3_batch
from .int_str import int2str
from .read_dump_lmps import prnt_dump_header


def _mode_value_array(mode: int) -> np.ndarray:
    """Return the per-atom array associated with a cluster/grain mode."""
    if mode == ccm.cluster_mode_type or mode == ccm.grain_mode_type:
        return fr.atomtype
    if mode == ccm.cluster_mode_cna:
        return fc.c_cna
    if mode == ccm.cluster_mode_acna:
        return fc.a_cna
    if mode == ccm.cluster_mode_mol:
        return fc.c_mol
    if mode == ccm.grain_mode_cnt:
        return fc.c_cnt
    if mode == ccm.grain_mode_acnt:
        return fc.a_cnt
    if mode == ccm.grain_mode_ptype:
        return fc.p_type
    if mode == ccm.grain_mode_diff:
        return cdc.drp_cm
    raise RuntimeError(f"Unknown cluster/grain mode: {mode}")


def check_clstr(mode: int, i1: int, i2: int, ival: int | None = None) -> bool:
    """Return True if atoms i1 and i2 belong to the same cluster."""
    if mode == ccm.cluster_mode_type:
        return int(fr.atomtype[i1]) == ival
    arr = _mode_value_array(mode)
    return arr[i1] == arr[i2]


def check_grain(
    mode: int,
    i1: int,
    threshold: float | None = None,
    targeti: int | None = None,
    cond_lt: bool = True,
) -> bool:
    """Return True if atom i1 is a valid grain member."""
    if mode == ccm.grain_mode_type:
        if targeti is None:
            raise RuntimeError("check_grain: no atom type target provided")
        return int(fr.atomtype[i1]) == targeti
    arr = _mode_value_array(mode)
    return bool(arr[i1] < threshold if cond_lt else arr[i1] > threshold)


def _grain_mask() -> np.ndarray:
    """Precompute boolean validity mask for all atoms in grain mode."""
    mc = fc.mode_clstr
    arr = _mode_value_array(mc.mode)
    if mc.mode == ccm.grain_mode_type:
        return arr == mc.itarget
    return (arr < mc.bound_val) if mc.cond_lt else (arr > mc.bound_val)


def _get_neighbors(atom_idx: int, nreq: int) -> tuple[int, np.ndarray, np.ndarray]:
    if nei.neilist is not None and nreq <= fc.max_n_nei:
        return nei.get_nneis_p(atom_idx, nreq)
    return nei.get_nneis(atom_idx, nreq)


def _mark_iterative(seed_atom: int, id_cl: int, grain_ok: np.ndarray | None) -> list[int]:
    """Iterative BFS flood-fill replacing recursion (prevents stack overflow on large grains)."""
    mc = fc.mode_clstr
    is_grain = mc.mode > ccm.cluster_mode_max
    mode_arr = None if is_grain else _mode_value_array(mc.mode)

    queue: deque[int] = deque([seed_atom])
    marked_members: list[int] = []

    while queue:
        atom = queue.popleft()
        if fc.clstr[atom] != 0:
            continue

        n_found, fnei, fnr = _get_neighbors(atom, ccm.nreq_mark)
        within_rc = fnr[:n_found] < mc.rc
        nbrs = fnei[:n_found][within_rc]

        if mc.saf > 0.0:
            ntot = 1 + int(nbrs.size)
            if is_grain:
                nok = int(grain_ok[atom]) + int(np.sum(grain_ok[nbrs]))
            elif mc.mode == ccm.cluster_mode_type:
                nok = int(np.sum(fr.atomtype[nbrs] == mc.itarget))
            else:
                nok = int(np.sum(mode_arr[nbrs] == mode_arr[atom]))

            if nok >= 1.0 + mc.saf * float(ntot - 1):
                fc.clstr[atom] = id_cl
                marked_members.append(atom)
            else:
                fc.clstr[atom] = -id_cl
                continue
        else:
            fc.clstr[atom] = id_cl
            marked_members.append(atom)

        # Expand to unvisited matching neighbors (up to n_tomark)
        limit = min(n_found, ccm.n_tomark)
        for idx in range(limit):
            if fnr[idx] < mc.rc:
                nb = int(fnei[idx])
                if fc.clstr[nb] != 0:
                    continue
                if is_grain:
                    if grain_ok[nb]:
                        queue.append(nb)
                elif mc.mode == ccm.cluster_mode_type:
                    if fr.atomtype[nb] == mc.itarget:
                        queue.append(nb)
                elif mode_arr[nb] == mode_arr[atom]:
                    queue.append(nb)

    return marked_members


def _mark_phase2(atom_idx: int) -> bool:
    """Assign unassigned grain border atom to majority-vote neighboring grain."""
    mc = fc.mode_clstr
    n_found, fnei, fnr = _get_neighbors(atom_idx, ccm.nreq_mark2)
    valid = fnr[:n_found] < mc.rc
    votes = fc.clstr[fnei[:n_found][valid]]
    votes = votes[votes > 0]
    if votes.size == 0:
        return False
    most_common, count = Counter(votes.tolist()).most_common(1)[0]
    if count > ccm.nreq_mark2 // 2:
        fc.clstr[atom_idx] = most_common
        return True
    return False


def comp_cluster() -> None:
    """Identify clusters or grains and store IDs in fc.clstr."""
    mc = fc.mode_clstr
    is_grain = mc.mode > ccm.cluster_mode_max
    fc.clstr[:] = 0
    fc.nclstr = 0
    grain_ok = _grain_mask() if is_grain else None

    if glb.debugmode:
        print(f"cluster mode={mc.mode} limit={ccm.cluster_mode_max}", file=sys.stderr)

    cid = 0
    for i in range(fr.natoms):
        if fc.clstr[i] != 0:
            continue
        if is_grain and not grain_ok[i]:
            fc.clstr[i] = ccm.MARK_NOT_CLUSTER
            continue

        cid += 1
        members = _mark_iterative(i, cid, grain_ok)
        if fc.clstr[i] < 0:
            cid -= 1
        elif len(members) <= ccm.n_min_clstr:
            fc.clstr[members] = ccm.MARK_NOT_CLUSTER
            cid -= 1

    fc.nclstr = cid

    if is_grain:
        for step in range(7):
            candidates = np.flatnonzero((fc.clstr <= 0) & grain_ok)
            n_changed = 0
            for atom_idx in candidates:
                if _mark_phase2(int(atom_idx)):
                    n_changed += 1
            if glb.debugmode:
                print(f"step {step + 1} changed {n_changed}")
            if n_changed <= 1:
                break


def prnt_clstr(
    csize: np.ndarray | None = None,
    cval: np.ndarray | None = None,
    nclstr_now: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized cluster statistics (COM, Rg, inertia, displacements)."""
    mc = fc.mode_clstr
    if nclstr_now is None:
        nclstr_now = fc.nclstr

    if csize is None:
        csize = np.zeros(nclstr_now, dtype=np.int32)
    else:
        csize[:] = 0
    if cval is None:
        cval = np.zeros(nclstr_now, dtype=np.float32)
    else:
        cval[:] = 0.0

    if nclstr_now == 0:
        return csize, cval

    valid_mask = fc.clstr > 0
    valid_atoms = np.flatnonzero(valid_mask)
    cids = fc.clstr[valid_atoms] - 1  # 0-based cluster index

    # Sizes and mean property values via bincount
    counts = np.bincount(cids, minlength=nclstr_now)
    csize[:] = counts[:nclstr_now].astype(np.int32)

    try:
        prop_arr = _mode_value_array(mc.mode).astype(np.float64)
        prop_vals = prop_arr[valid_atoms]
    except RuntimeError:
        prop_vals = np.zeros(valid_atoms.size, dtype=np.float64)

    sums = np.bincount(cids, weights=prop_vals, minlength=nclstr_now)
    nonzero = csize > 0
    cval[nonzero] = (sums[nonzero] / csize[nonzero]).astype(np.float32)

    # Periodic center of mass: anchor each cluster to its first atom, average PBC offsets
    clstr_cntr = np.zeros((nclstr_now, 3), dtype=np.float32)
    first_pos = np.zeros((nclstr_now, 3), dtype=np.float32)
    # Record one anchor position per cluster
    first_pos[cids] = fr.xp[valid_atoms]
    rel = fr.v_minus(fr.xp[valid_atoms], first_pos[cids])
    for dim in range(3):
        dim_sum = np.bincount(cids, weights=rel[:, dim], minlength=nclstr_now)
        clstr_cntr[nonzero, dim] = first_pos[nonzero, dim] + (dim_sum[nonzero] / csize[nonzero]).astype(np.float32)
    clstr_cntr[nonzero] = fr.v_fold(clstr_cntr[nonzero])

    # Radius of gyration & inertia tensor (vectorized over all valid atoms)
    rvec = fr.v_minus(fr.xp[valid_atoms], clstr_cntr[cids]).astype(np.float64)
    r2 = np.sum(rvec * rvec, axis=1)
    rgr_sum = np.bincount(cids, weights=r2, minlength=nclstr_now)
    big = csize > 1
    clstr_rgr = np.zeros(nclstr_now, dtype=np.float32)
    clstr_rgr[big] = np.sqrt(rgr_sum[big] / csize[big]).astype(np.float32)

    # Displacements if computed
    clstr_disp_norm = np.zeros(nclstr_now, dtype=np.float32)
    clstr_disp_sum = np.zeros(nclstr_now, dtype=np.float32)
    if cdc.kcalc_dr and cdc.dxp is not None:
        dxv = cdc.dxp[valid_atoms].astype(np.float64)
        disp_vec = np.zeros((nclstr_now, 3), dtype=np.float64)
        for dim in range(3):
            disp_vec[:, dim] = np.bincount(cids, weights=dxv[:, dim], minlength=nclstr_now)
        disp_mags = np.linalg.norm(dxv, axis=1)
        disp_mag_sum = np.bincount(cids, weights=disp_mags, minlength=nclstr_now)
        clstr_disp_norm[big] = (np.linalg.norm(disp_vec[big], axis=1) / csize[big]).astype(np.float32)
        clstr_disp_sum[big] = (disp_mag_sum[big] / csize[big]).astype(np.float32)

    # Inertia tensors: batched 3x3 eigensolve
    clstr_eigni = np.zeros((nclstr_now, 3), dtype=np.float32)
    clstr_eign_a = np.zeros((nclstr_now, 3), dtype=np.float32)
    if np.any(big):
        big_idx = np.flatnonzero(big)
        rx, ry, rz = rvec[:, 0], rvec[:, 1], rvec[:, 2]
        ixx = np.bincount(cids, weights=ry * ry + rz * rz, minlength=nclstr_now)
        iyy = np.bincount(cids, weights=rx * rx + rz * rz, minlength=nclstr_now)
        izz = np.bincount(cids, weights=rx * rx + ry * ry, minlength=nclstr_now)
        ixy = -np.bincount(cids, weights=rx * ry, minlength=nclstr_now)
        ixz = -np.bincount(cids, weights=rx * rz, minlength=nclstr_now)
        iyz = -np.bincount(cids, weights=ry * rz, minlength=nclstr_now)

        inv_n = 1.0 / csize[big_idx].astype(np.float64)
        mats = np.empty((big_idx.size, 3, 3), dtype=np.float64)
        mats[:, 0, 0] = ixx[big_idx] * inv_n
        mats[:, 1, 1] = iyy[big_idx] * inv_n
        mats[:, 2, 2] = izz[big_idx] * inv_n
        mats[:, 0, 1] = mats[:, 1, 0] = ixy[big_idx] * inv_n
        mats[:, 0, 2] = mats[:, 2, 0] = ixz[big_idx] * inv_n
        mats[:, 1, 2] = mats[:, 2, 1] = iyz[big_idx] * inv_n

        evals, evecs = get_eigen3x3_batch(mats)
        clstr_eigni[big_idx] = evals
        # Elevation angle of each eigenvector column
        for k in range(3):
            vx = evecs[:, 0, k]
            vy = evecs[:, 1, k]
            vz = evecs[:, 2, k]
            clstr_eign_a[big_idx, k] = np.arctan2(vz, np.hypot(vx, vy))

    big_sizes = csize[big]
    cnavg = float(big_sizes.size)
    csizeavg = float(big_sizes.sum()) / max(1.0, cnavg)
    cavgstd = math.sqrt(float(np.sum((big_sizes - csizeavg) ** 2)) / max(1.0, cnavg))
    print(f"clavg:  {csizeavg}  {cavgstd}  {cnavg}  {int(csize.max())}")

    maxncl = [
        int(csize[(cval >= i) & (cval < i + 1)].max())
        if np.any((cval >= i) & (cval < i + 1))
        else 0
        for i in range(ccm.minctype, ccm.maxctype + 1)
    ]
    print(f"cl:  {maxncl}")

    if glb.dumpmode or glb.debugmode:
        dmp_clstr()
        out_name = f"clssz.{int2str(fr.iframetime)}.txt"
        lines = [
            "# j size val rgr cntr(x,y,z) eigenri^2(larg,small,smallest) "
            "disp_clstr_norm disp_clstr_sum\n"
        ]
        lines.extend(
            f"{j + 1:7d} {csize[j]:7d} {cval[j]:12.4e} {clstr_rgr[j]:12.4e} "
            f"{clstr_cntr[j, 0]:12.4e} {clstr_cntr[j, 1]:12.4e} {clstr_cntr[j, 2]:12.4e} "
            f"{clstr_eigni[j, 0]:12.4e} {clstr_eigni[j, 1]:12.4e} {clstr_eigni[j, 2]:12.4e} "
            f"{clstr_eign_a[j, 0]:12.4e} {clstr_eign_a[j, 1]:12.4e} {clstr_eign_a[j, 2]:12.4e} "
            f"{clstr_disp_norm[j]:12.4e} {clstr_disp_sum[j]:12.4e}\n"
            for j in range(nclstr_now)
        )
        with open(out_name, "w", encoding="utf-8", buffering=1 << 20) as f:
            f.writelines(lines)

    return csize, cval


def dmp_clstr() -> None:
    """Write per-atom cluster dump file."""
    mc = fc.mode_clstr
    try:
        vals = _mode_value_array(mc.mode).astype(np.float32)
    except RuntimeError:
        vals = np.zeros(fr.natoms, dtype=np.float32)

    outfile_name = f"clstr.{int2str(fr.iframetime)}.dmo"
    xp = fr.xp
    atypes = fr.atomtype
    clstr = fc.clstr
    lines = [
        f"{atypes[i]:3d} {i + 1:8d} {xp[i, 0]:10.3f} {xp[i, 1]:10.3f} {xp[i, 2]:10.3f} "
        f"{clstr[i]:10d} {vals[i]:10.3f}\n"
        for i in range(fr.natoms)
    ]
    with open(outfile_name, "w", encoding="utf-8", buffering=1 << 20) as f:
        prnt_dump_header(f, " c_clstr c_val ")
        f.writelines(lines)
