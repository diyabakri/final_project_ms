"""Precomputed exact, scaled, and logarithmic factorial tables."""

from __future__ import annotations

import math
import numpy as np

NDFACT: int = 400
NFACTMAX: int = 78

# Precomputed exact integer factorials for O(1) lookup
_EXACT_FACT: tuple[int, ...] = tuple(math.factorial(i) for i in range(NFACTMAX + 1))

# Persistent tables (initialized cleanly at import for zero runtime overhead)
dlfac: np.ndarray = np.zeros(NDFACT + 1, dtype=np.float64)
dl2fac: np.ndarray = np.zeros(NDFACT + 1, dtype=np.float64)
xafac: np.ndarray = np.ones(NFACTMAX + 1, dtype=np.float64)


def init_factorial() -> None:
    """Populate dlfac, dl2fac, and scaled xafac = i! * 0.1^i tables."""
    idx = np.arange(1, NDFACT + 1, dtype=np.float64)
    dlfac[0] = 0.0
    np.cumsum(np.log(idx), out=dlfac[1:])

    dl2fac[0] = 0.0
    np.cumsum(np.log(2.0 * idx + 1.0), out=dl2fac[1:])

    xafac[0] = 1.0
    for i in range(1, NFACTMAX + 1):
        xafac[i] = float(i) * xafac[i - 1] * 0.1


def factorial(n: int) -> int:
    """Return exact n! for 0 <= n <= NFACTMAX."""
    if n < 0 or n > NFACTMAX:
        raise ValueError(f"Error in factorial n={n}, nmax={NFACTMAX}")
    return _EXACT_FACT[n]


def factorial2(n: int) -> float:
    """Return scaled factorial n! * 0.1^n from xafac."""
    if n < 0 or n > NFACTMAX:
        raise ValueError(f"Error in factorial2 n={n}")
    return float(xafac[n])


# Initialize tables eagerly so wigner / factorial2 are always ready
init_factorial()
