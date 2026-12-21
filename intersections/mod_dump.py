"""Optimized CLI entrypoint mirroring mod_dump.py.

Usage:
    python -m src_python_opt.mod_dump stp.dmp.1 rcell 4.0 addi 2 0.9 addv 2
"""

from __future__ import annotations

import sys
import time

from . import addiv as adv
from . import frame as fr
from . import global_ as glb
from . import mod_dump_control_subs
from . import neighbors as nei
from . import read_dump_lmps


def main(argv: list[str] | None = None) -> None:
    """Read LAMMPS dump frames, build spatial index, and insert defects."""
    in_fp, rcell = mod_dump_control_subs.mod_dump_read_params(argv)
    nei.rcell = rcell

    try:
        while True:
            feof = read_dump_lmps.read_dump_file(in_fp)
            if feof:
                if glb.debugmode:
                    print("no more dumps to read - done", file=sys.stderr)
                break

            nei.fill_cells()
            print("MODDUMP: done fill cells", file=sys.stderr)

            nei.fill_neilist()
            print("MODDUMP: done fill nei", file=sys.stderr)

            adv.do_addiv()
    finally:
        if in_fp is not sys.stdin:
            in_fp.close()


if __name__ == "__main__":
    t0 = time.perf_counter()
    main(sys.argv[1:])
    print(f"Total execution time: {time.perf_counter() - t0:.2f} seconds")
