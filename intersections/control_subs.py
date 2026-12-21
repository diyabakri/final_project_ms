"""Command-line argument parser for the main mdanlz analysis workflow."""

from __future__ import annotations

import sys
from typing import TextIO

import numpy as np

from . import cluster_com as ccm
from . import comp_dr_com as cdc
from . import comp_drn
from . import comp_hrdr
from . import comp_mix_prof
from . import comp_ql_com as cqc
from . import comp_rotz_com as crc
from . import frame as fr
from . import frame_com as fc
from . import global_ as glb


def _reset_defaults() -> None:
    fr.pbc = np.array([True, True, True], dtype=bool)
    fr.kread_vel = False
    cdc.dr_min = 1.5
    fc.rc_avgcna = 0.0
    fc.rc_avgcnt = 0.0
    fc.rc_avg = 0.0
    fc.rc_ptype = 0.0
    fc.mode_clstr.rc = 0.0
    fc.mode_clstr.mode = 0
    fc.mode_clstr.itarget = 0
    fc.mode_clstr.saf = 0.0
    fc.mode_clstr.bound_val = -1.0
    cqc.nreq_ql = 12
    fc.nreq_acnt = 11
    crc.nreq_rotz = 12
    ccm.n_min_clstr = 50
    comp_hrdr.hrdr_d = 2.0
    comp_hrdr.nin_hrdr = 0
    comp_hrdr.nhrdr_seek = 100_000_000
    comp_hrdr.key_hrdr_fltr = 0
    fc.kcalc_ptype = False
    fc.k_clstr = False
    crc.kcalc_rotz = False
    fc.kapower = 1


def _configure_cluster_mode() -> None:
    mode = fc.mode_clstr.mode
    if mode == ccm.cluster_mode_type:
        if fc.mode_clstr.itarget <= 0:
            fc.mode_clstr.itarget = 1
    elif mode == ccm.cluster_mode_mol:
        fc.kread_mol = True
    elif mode == ccm.cluster_mode_cna:
        fc.kavrg_cna = True
    elif mode == ccm.cluster_mode_acna:
        fc.kavrg_cna = True
        if not fc.kcalc_cna:
            fc.kread_cna = True
    elif mode == ccm.grain_mode_cnt:
        fc.kread_cnt = True
        if fc.mode_clstr.bound_val == -1.0:
            fc.mode_clstr.bound_val = 1.0
    elif mode == ccm.grain_mode_acnt:
        fc.kavrg_cnt = True
        if not fc.kcalc_cnt:
            fc.kread_cnt = True
        if fc.mode_clstr.bound_val == -1.0:
            fc.mode_clstr.bound_val = 1.0
    elif mode == ccm.grain_mode_diff:
        if not cdc.kcalc_dr:
            print("requested dr cluster but no dr calc definition", file=sys.stderr)
            raise SystemExit("STOP")


def read_params(argv: list[str] | None = None) -> tuple[TextIO, float]:
    """Parse CLI arguments, configure analysis modules, and open input dump."""
    if argv is None:
        argv = sys.argv[1:]
    if len(argv) < 1:
        print(f"Error... # of arguments={len(argv)}  go read the book")
        raise SystemExit("STOP")

    _reset_defaults()
    rcell = 0.0
    fname = argv[0]
    iarg = 1

    while iarg < len(argv):
        buf = argv[iarg]
        if buf == "rcell":
            iarg += 1
            rcell = float(argv[iarg])
            if fc.rc_avg == 0.0:
                fc.rc_avg = rcell
            if fc.rc_avgcna == 0.0:
                fc.rc_avgcna = fc.rc_avg
            if fc.rc_avgcnt == 0.0:
                fc.rc_avgcnt = fc.rc_avg
            if fc.mode_clstr.rc == 0.0:
                fc.mode_clstr.rc = fc.rc_avg
        elif buf == "nacnt":
            iarg += 1
            fc.nreq_acnt = int(argv[iarg])
        elif buf == "pbc":
            for dim in range(3):
                iarg += 1
                fr.pbc[dim] = int(argv[iarg]) == 1
        elif buf == "rotz":
            crc.kcalc_rotz = True
            iarg += 1
            crc.nreq_rotz = int(argv[iarg])
        elif buf == "kq":
            cqc.kcalc_ql = True
            iarg += 1
            cqc.ql_req = min(int(argv[iarg]), cqc.ql_lmax)
        elif buf == "kw":
            cqc.kcalc_wl = True
            cqc.kcalc_ql = True
            iarg += 1
            cqc.wl_req = min(int(argv[iarg]), cqc.ql_lmax)
            cqc.ql_req = max(cqc.ql_req, cqc.wl_req)
        elif buf == "kcna":
            print("CNA not implemented yet", file=sys.stderr)
            raise SystemExit("STOP")
        elif buf == "kacna":
            fc.kavrg_cna = True
            if not fc.kcalc_cna:
                fc.kread_cna = True
        elif buf == "kacnt":
            fc.kavrg_cnt = True
            if not fc.kcalc_cnt:
                fc.kread_cnt = True
        elif buf == "kapower":
            iarg += 1
            fc.kapower = float(argv[iarg])
        elif buf == "ptype":
            fc.kcalc_ptype = True
            fc.rc_ptype = rcell
            iarg += 1
            fc.p_type_target = int(argv[iarg])
        elif buf == "rclstr":
            iarg += 1
            fc.mode_clstr.rc = float(argv[iarg])
        elif buf == "clstr":
            fc.k_clstr = True
            fc.mode_clstr.cond_lt = True
            iarg += 1
            fc.mode_clstr.mode = int(argv[iarg])
            iarg += 1
            fc.mode_clstr.saf = float(argv[iarg])
            if fc.mode_clstr.mode >= 10:
                iarg += 1
                if fc.mode_clstr.mode == ccm.grain_mode_type:
                    fc.mode_clstr.itarget = int(argv[iarg])
                else:
                    fc.mode_clstr.bound_val = float(argv[iarg])
            _configure_cluster_mode()
        elif buf == "c_gt":
            fc.mode_clstr.cond_lt = False
        elif buf == "c_lt":
            fc.mode_clstr.cond_lt = True
        elif buf == "n_clstr":
            iarg += 1
            ccm.n_min_clstr = int(argv[iarg])
        elif buf == "dr":
            cdc.kcalc_dr = True
            iarg += 1
            cdc.dr_min = float(argv[iarg])
            if cdc.dr_min > 5.0 or cdc.dr_min <= 0.0:
                print(f"dr_min={cdc.dr_min} ! possible ERR", file=sys.stderr)
        elif buf == "drn":
            comp_drn.kcalc_drn = True
            iarg += 1
            comp_drn.drn_min = float(argv[iarg])
        elif buf == "hrdr":
            iarg += 1
            comp_hrdr.nin_hrdr = int(argv[iarg])
        elif buf == "nhrdr":
            iarg += 1
            comp_hrdr.nhrdr_seek = int(argv[iarg])
        elif buf == "rdr_fltr":
            iarg += 1
            comp_hrdr.key_hrdr_fltr = int(argv[iarg])
            if comp_hrdr.key_hrdr_fltr == 1:
                iarg += 1
                comp_hrdr.r_hrdr_min = float(argv[iarg])
                iarg += 1
                comp_hrdr.r_hrdr_max = float(argv[iarg])
        elif buf == "mixprf":
            iarg += 1
            comp_mix_prof.key_calc_mix_prof = True
            comp_mix_prof.prof_type = int(argv[iarg])
            iarg += 1
            comp_mix_prof.prof_dr = float(argv[iarg])
            if comp_mix_prof.prof_dr < 1.0 or comp_mix_prof.prof_dr > 50.0:
                print(f"prof_dr={comp_mix_prof.prof_dr} are you sure?", file=sys.stderr)
                raise SystemExit("bad prof_dr")
        elif buf == "dmp":
            glb.dumpmode = True
        elif buf == "d":
            glb.debugmode = True
        else:
            print(f"ERROR – unknown option in control_subs: {buf}")
            prnt_help()
            raise SystemExit("STOP")
        iarg += 1

    if rcell == 0.0:
        print("ERROR: can not run without rcell (should be at least 3 A)")
        prnt_help()
        raise SystemExit("STOP")

    if fname == "stdin":
        return sys.stdin, rcell
    return open(fname, "r", encoding="utf-8", buffering=1 << 20), rcell


def prnt_help() -> None:
    print(" minimal usage: xxx <input_fname> rcell <r> ", file=sys.stderr)
    print(" clstr <int=mode> <real=thresh>", file=sys.stderr)
    print(" dr <r> | drn <r> | hrdr <n> | nhrdr <n> | mixprf <type> <dr>", file=sys.stderr)
    print(" keys: pbc <x> <y> <z> | kacna | kacnt | kw <l> | kq <l> | d | dmp", file=sys.stderr)
