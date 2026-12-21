"""Fast bulk LAMMPS dump reader and writer."""

from __future__ import annotations

import itertools
import sys
from typing import TextIO

import numpy as np

from . import frame as fr
from . import frame_com as fc
from .parse_line_ml import MAXWORDS, parse_space_line
from .v3d import M33INV, v_len

col_type: list[str] = [""] * MAXWORDS
ncol: int = 0


def _get_dump_header(fp: TextIO) -> bool:
    """Parse one LAMMPS dump header. Return True on EOF, False on success."""
    global ncol, col_type

    fr.tilt_vec[:] = 0.0
    gotit = {"T": False, "N": False, "B": False, "A": False}

    for raw in fp:
        words = parse_space_line(raw)
        if not words:
            continue
        if words[0] == "ITEM:":
            tag = words[1] if len(words) > 1 else ""
            if tag == "TIMESTEP":
                fr.frametime = float(next(fp).strip())
                fr.iframetime = round(fr.frametime)
                gotit["T"] = True
            elif tag == "NUMBER":
                fr.natoms = int(next(fp).strip())
                gotit["N"] = True
            elif tag == "BOX":
                tilt_mode = words[3] if len(words) > 3 else "pp"
                if tilt_mode == "xy":
                    fr.tilted = True
                    for dim in range(3):
                        vals = [float(x) for x in next(fp).split()]
                        fr.boxb[dim, :] = vals[:2]
                        fr.tilt_vec[dim] = vals[2] if len(vals) > 2 else 0.0
                else:
                    fr.tilted = False
                    for dim in range(3):
                        vals = [float(x) for x in next(fp).split()]
                        fr.boxb[dim, :] = vals[:2]

                tv = fr.tilt_vec
                fr.cornerl[0] = fr.boxb[0, 0] - min(0.0, tv[0], tv[1], tv[0] + tv[1])
                fr.cornerh[0] = fr.boxb[0, 1] - max(0.0, tv[0], tv[1], tv[0] + tv[1])
                fr.cornerl[1] = fr.boxb[1, 0] - min(0.0, tv[2])
                fr.cornerh[1] = fr.boxb[1, 1] - max(0.0, tv[2])
                fr.cornerl[2] = fr.boxb[2, 0]
                fr.cornerh[2] = fr.boxb[2, 1]
                fr.box[:] = np.abs(fr.cornerh - fr.cornerl)
                fr.boxo2 = fr.box * np.float32(0.5)

                if fr.tilted:
                    fr.basemat[0, :] = [fr.cornerh[0] - fr.cornerl[0], 0.0, 0.0]
                    fr.basemat[1, :] = [tv[0], fr.cornerh[1] - fr.cornerl[1], 0.0]
                    fr.basemat[2, :] = [tv[1], tv[2], fr.cornerh[2] - fr.cornerl[2]]
                    fr.ibasemat = M33INV(fr.basemat)
                    fr.lbase[0] = v_len(fr.basemat[0, :])
                    fr.lbase[1] = v_len(fr.basemat[1, :])
                    fr.lbase[2] = v_len(fr.basemat[2, :])
                    fr.lbaseo2 = fr.lbase * np.float32(0.5)
                gotit["B"] = True
            elif tag == "ATOMS":
                ncol = len(words) - 2
                col_type[:ncol] = words[2: 2 + ncol]
                gotit["A"] = True
            else:
                print(f"ERR get_dump_header: unknown input={raw.rstrip()}", file=sys.stderr)
                break
        if all(gotit.values()):
            return False
    return True


def _resolve_columns() -> dict[str, int]:
    """Map column names to 0-based indices and validate required fields."""
    col_map = {name: idx for idx, name in enumerate(col_type[:ncol])}
    for req in ("id", "type", "x", "y", "z"):
        if req not in col_map:
            raise RuntimeError(f"incomplete dump header: missing '{req}'")
    if fc.kread_cna and "c_cna" not in col_map:
        raise RuntimeError(f"ERR: requested c_cna is missing in {col_type[:ncol]}")
    if fc.kread_cnt and "c_cnt" not in col_map:
        raise RuntimeError(f"ERR: requested c_cnt is missing in {col_type[:ncol]}")
    if fr.kread_vel and not all(k in col_map for k in ("vx", "vy", "vz")):
        raise RuntimeError("ERR: failed to locate needed velocities (vx, vy, vz)")
    if fc.kread_mol and "mol" not in col_map:
        raise RuntimeError("ERR: failed to locate needed mol field")
    return col_map


def _get_dump_atoms(fp: TextIO) -> None:
    """Bulk-parse atom block into frame arrays using C-level NumPy fromstring."""
    col_map = _resolve_columns()
    fr.alloc_frame()
    fc.alloc_frame_com(fr.natoms)

    # Read exactly natoms lines in one C-accelerated slice and parse numeric matrix
    raw_block = "".join(itertools.islice(fp, fr.natoms))
    flat = np.fromstring(raw_block, dtype=np.float64, sep=" ")
    expected = fr.natoms * ncol
    if flat.size != expected:
        raise RuntimeError(
            f"Malformed atom block: expected {expected} numbers ({fr.natoms}x{ncol}), got {flat.size}"
        )
    data = flat.reshape(fr.natoms, ncol)

    ids = data[:, col_map["id"]].astype(np.int64) - 1
    if ids.max() >= fr.natoms or ids.min() < 0:
        raise RuntimeError("partial file or out-of-range atom id – not implemented yet")

    fr.xp[ids, 0] = data[:, col_map["x"]].astype(np.float32)
    fr.xp[ids, 1] = data[:, col_map["y"]].astype(np.float32)
    fr.xp[ids, 2] = data[:, col_map["z"]].astype(np.float32)
    fr.atomtype[ids] = data[:, col_map["type"]].astype(np.int32)

    if fc.kread_mol:
        fc.c_mol[ids] = data[:, col_map["mol"]].astype(np.int32)
    if fc.kread_cna:
        fc.c_cna[ids] = data[:, col_map["c_cna"]].astype(np.int32)
    if fc.kread_cnt:
        fc.c_cnt[ids] = data[:, col_map["c_cnt"]].astype(np.float32)
    if fr.kread_vel:
        fr.vxp[ids, 0] = data[:, col_map["vx"]].astype(np.float32)
        fr.vxp[ids, 1] = data[:, col_map["vy"]].astype(np.float32)
        fr.vxp[ids, 2] = data[:, col_map["vz"]].astype(np.float32)

    fr.ntypes = int(fr.atomtype.max()) if fr.natoms > 0 else 0


def read_dump_file(fp: TextIO) -> bool:
    """Read one frame (header + atoms). Return True on EOF, False otherwise."""
    feof = _get_dump_header(fp)
    if not feof:
        _get_dump_atoms(fp)
    return feof


def prnt_dump_header(fp: TextIO, dump_head: str) -> None:
    """Write a LAMMPS dump header to open file fp."""
    lines = [
        "ITEM: TIMESTEP\n",
        f"{fr.iframetime:12d}\n",
        "ITEM: NUMBER OF ATOMS\n",
        f"{fr.natoms:12d}\n",
    ]
    if np.any(fr.tilt_vec != 0.0):
        lines.extend([
            "ITEM: BOX BOUNDS xy xz yz pp pp pp\n",
            f"{fr.boxb[0, 0]:10.3f} {fr.boxb[0, 1]:10.3f} {fr.tilt_vec[0]:10.3f}\n",
            f"{fr.boxb[1, 0]:10.3f} {fr.boxb[1, 1]:10.3f} {fr.tilt_vec[1]:10.3f}\n",
            f"{fr.boxb[2, 0]:10.3f} {fr.boxb[2, 1]:10.3f} {fr.tilt_vec[2]:10.3f}\n",
        ])
    else:
        lines.extend([
            "ITEM: BOX BOUNDS pp pp pp\n",
            f"{fr.boxb[0, 0]:10.3f} {fr.boxb[0, 1]:10.3f}\n",
            f"{fr.boxb[1, 0]:10.3f} {fr.boxb[1, 1]:10.3f}\n",
            f"{fr.boxb[2, 0]:10.3f} {fr.boxb[2, 1]:10.3f}\n",
        ])
    lines.append(f"ITEM: ATOMS type id x y z {dump_head.strip()}\n")
    fp.writelines(lines)
