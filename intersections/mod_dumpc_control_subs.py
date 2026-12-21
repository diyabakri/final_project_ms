"""Command-line argument parser for mod_dumpc (carbon cluster insertion)."""

from __future__ import annotations

import sys
from typing import TextIO

import numpy as np

from . import addc
from . import comp_dr_com as cdc
from . import frame as fr
from . import frame_com as fc
from . import global_ as glb


def mod_dumpc_read_params(argv: list[str] | None = None) -> tuple[TextIO, float]:
    """Parse CLI arguments for mod_dumpc and open input dump."""
    if argv is None:
        argv = sys.argv[1:]
    if len(argv) < 1:
        print(f"Error... # of arguments={len(argv)}  go read the book")
        raise SystemExit("STOP")

    fr.pbc = np.array([True, True, True], dtype=bool)
    fr.kread_vel = False
    addc.key_gb = False
    cdc.dr_min = 1.5
    rcell = 0.0
    addc.cnt_max = 4.0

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
        elif buf == "key_gb":
            addc.key_gb = True
        elif buf == "naddc":
            fc.kread_cnt = True
            fr.kread_vel = True
            if len(argv) < iarg + 3:
                print("illegal naddc – naddc <n> <ninc>", file=sys.stderr)
                raise SystemExit("STOP")
            iarg += 1
            addc.naddc = int(argv[iarg])
            iarg += 1
            addc.ninc = int(argv[iarg])
        elif buf == "cnt_max":
            iarg += 1
            addc.cnt_max = float(argv[iarg])
        elif buf == "dmp":
            glb.dumpmode = True
        elif buf == "d":
            glb.debugmode = True
        else:
            print(f"ERROR – unknown option in mod_dumpc_control_subs: {buf}")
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
    print(" minimal usage: mod_dumpc <input_fname> rcell <r> naddc <n> <ninc>", file=sys.stderr)
