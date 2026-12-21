"""Command-line argument parser for mod_dump (interstitial/vacancy insertion)."""

from __future__ import annotations

import sys
from typing import TextIO

import numpy as np

from . import addiv
from . import comp_dr_com as cdc
from . import frame as fr
from . import frame_com as fc
from . import global_ as glb


def mod_dump_read_params(argv: list[str] | None = None) -> tuple[TextIO, float]:
    """Parse CLI arguments for mod_dump and open input dump."""
    if argv is None:
        argv = sys.argv[1:]
    if len(argv) < 1:
        print(f"Error... # of arguments={len(argv)}  go read the book")
        raise SystemExit("STOP")

    fr.pbc = np.array([True, True, True], dtype=bool)
    fr.kread_vel = False
    cdc.dr_min = 1.5
    rcell = 0.0
    addiv.cnt_max = 4.0

    fname = argv[0]
    iarg = 1
    while iarg < len(argv):
        buf = argv[iarg]
        if buf == "rcell":
            iarg += 1
            rcell = float(argv[iarg])
        elif buf == "pbc":
            for dim in range(3):
                iarg += 1
                fr.pbc[dim] = int(argv[iarg]) == 1
        elif buf == "power":
            iarg += 1
            glb.power = float(argv[iarg])
        elif buf == "v":
            glb.velocities = False
            fr.kread_vel = False
        elif buf == "z":
            glb.z_bool = True
        elif buf == "addi":
            if glb.velocities:
                fr.kread_vel = True
            fc.kread_cnt = True
            if len(argv) < iarg + 3:
                print("illegal addi – addi <n_i> <r_i>", file=sys.stderr)
                raise SystemExit("STOP")
            iarg += 1
            addiv.naddi = int(argv[iarg])
            iarg += 1
            addiv.raddi = float(argv[iarg])
        elif buf == "addv":
            fc.kread_cnt = True
            iarg += 1
            addiv.naddv = int(argv[iarg])
        elif buf == "cnt_max":
            iarg += 1
            addiv.cnt_max = float(argv[iarg])
        elif buf == "dmp":
            glb.dumpmode = True
        elif buf == "d":
            glb.debugmode = True
        else:
            print(f"ERROR – unknown option in mod_dump_control_subs: {buf}")
            prnt_help()
            raise SystemExit("STOP")
        iarg += 1

    if rcell == 0.0:
        print("ERROR: can not run without rcell")
        prnt_help()
        raise SystemExit("STOP")

    if fname == "stdin":
        return sys.stdin, rcell
    return open(fname, "r", encoding="utf-8", buffering=1 << 20), rcell


def prnt_help() -> None:
    print(" minimal usage: mod_dump <input_fname> rcell <r> addi <n> <r> addv <n>", file=sys.stderr)
