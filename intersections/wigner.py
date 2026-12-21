"""Memoized Wigner 3-J, 6-J, 9-J symbols and Clebsch-Gordan coefficients.

All angular momentum arguments are doubled integers (2*j, 2*m), matching Fortran.
"""

from __future__ import annotations

from functools import lru_cache
import math

from .mod_factorial import xafac


@lru_cache(maxsize=8192)
def THREEJ(J1: int, J2: int, J: int, M1: int, M2: int, M: int) -> float:
    """Wigner 3-J symbol (doubled J/M arguments)."""
    if (
        M1 + M2 != -M
        or abs(M1) > abs(J1)
        or abs(M2) > abs(J2)
        or abs(M) > abs(J)
        or J > J1 + J2
        or J < abs(J1 - J2)
    ):
        return 0.0

    zmin = max(0, -(J - J2 + M1), -(J - J1 - M2))
    zmax = min(J1 + J2 - J, J2 + M2, J1 - M1)
    if zmin > zmax:
        return 0.0

    cc = 0.0
    for z in range(zmin, zmax + 1, 2):
        ja = z // 2
        jb = (J1 + J2 - J - z) // 2
        jc = (J1 - M1 - z) // 2
        jd = (J2 + M2 - z) // 2
        je = (J - J2 + M1 + z) // 2
        jf = (J - J1 - M2 + z) // 2
        fase = -1.0 if (ja & 1) else 1.0
        cc += fase / (
            xafac[ja] * xafac[jb] * xafac[jc] * xafac[jd] * xafac[je] * xafac[jf]
        )

    ja = (J1 + J2 - J) // 2
    jb = (J1 - J2 + J) // 2
    jc = (-J1 + J2 + J) // 2
    jd = (J1 + M1) // 2
    je = (J1 - M1) // 2
    jf = (J2 + M2) // 2
    jg = (J2 - M2) // 2
    jh = (J - M) // 2
    ji = (J + M) // 2
    jj = (J1 + J2 + J + 2) // 2

    pref1 = math.sqrt(float(J + 1) * xafac[ja] * xafac[jb] * xafac[jc] * xafac[jd])
    pref2 = math.sqrt(xafac[je] * xafac[jf] * xafac[jg] * xafac[jh] * xafac[ji] / xafac[jj])
    phase = -1.0 if (((J1 - J2 - M) // 2) & 1) else 1.0
    return phase * (pref1 * pref2 * cc) / math.sqrt(10.0 * float(J + 1))


@lru_cache(maxsize=4096)
def XG(L1: int, M1: int, L2: int, M2: int, L: int, M: int) -> float:
    """Clebsch-Gordan coefficient (doubled J/M arguments)."""
    if M1 + M2 != M:
        return 0.0
    if L < abs(L1 - L2) or L > (L1 + L2):
        return 0.0
    if abs(M1) > L1 or abs(M2) > L2 or abs(M) > L:
        return 0.0
    ll = (L1 - L2 + M) // 2
    sign = -1.0 if (ll & 1) else 1.0
    return sign * math.sqrt(float(L + 1)) * THREEJ(L1, L2, L, M1, M2, -M)


@lru_cache(maxsize=4096)
def DTR(J1: int, J2: int, J3: int) -> float:
    """Triangle coefficient Delta(j1, j2, j3) (doubled arguments)."""
    if abs(J1 - J2) > J3 or J1 + J2 < J3:
        return 0.0
    jd = (J1 + J2 + J3) // 2 + 1
    ja = (J1 + J2 - J3) // 2
    jb = (J1 - J2 + J3) // 2
    jc = (-J1 + J2 + J3) // 2
    return math.sqrt(xafac[ja] * xafac[jb] * xafac[jc] / xafac[jd] / 10.0)


@lru_cache(maxsize=4096)
def SIXJ(J1: int, J2: int, J3: int, L1: int, L2: int, L3: int) -> float:
    """Wigner 6-J symbol (doubled arguments)."""
    d1 = DTR(J1, J2, J3)
    if d1 == 0.0:
        return 0.0
    d2 = DTR(J1, L2, L3)
    if d2 == 0.0:
        return 0.0
    d3 = DTR(L1, J2, L3)
    if d3 == 0.0:
        return 0.0
    d4 = DTR(L1, L2, J3)
    if d4 == 0.0:
        return 0.0

    zmin = max(J1 + J2 + J3, J1 + L2 + L3, L1 + J2 + L3, L1 + L2 + J3)
    zmax = min(J1 + J2 + L1 + L2, J2 + J3 + L2 + L3, J3 + J1 + L3 + L1)
    cc = 0.0
    for z in range(zmin, zmax + 1, 2):
        ja = z // 2 + 1
        jb = (z - J1 - J2 - J3) // 2
        jc = (z - J1 - L2 - L3) // 2
        jd = (z - L1 - J2 - L3) // 2
        je = (z - L1 - L2 - J3) // 2
        jf = (J1 + J2 + L1 + L2 - z) // 2
        jg = (J2 + J3 + L2 + L3 - z) // 2
        jh = (J3 + J1 + L3 + L1 - z) // 2
        fase = -1.0 if ((z // 2) & 1) else 1.0
        ccd = fase * xafac[ja] / (xafac[jb] * xafac[jc] * xafac[jd] * xafac[je] * xafac[jf])
        cc += ccd / (xafac[jg] * xafac[jh])
    return d1 * d2 * d3 * d4 * cc * 10.0


@lru_cache(maxsize=2048)
def ANINEJ(
    J1: int, J2: int, J12: int,
    J3: int, J4: int, J34: int,
    J13: int, J24: int, J: int,
) -> float:
    """Wigner 9-J symbol (doubled arguments)."""
    cc = 0.0
    for jp in range(abs(J - J1), J + J1 + 1, 2):
        cg1 = SIXJ(J1, J3, J13, J24, J, jp)
        if cg1 == 0.0:
            continue
        cg2 = SIXJ(J2, J4, J24, J3, jp, J34)
        if cg2 == 0.0:
            continue
        cg3 = SIXJ(J12, J34, J, jp, J1, J2)
        si = -1.0 if (jp & 1) else 1.0
        cc += si * float(jp + 1) * cg1 * cg2 * cg3
    return cc
