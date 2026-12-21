"""Vectorized Legendre polynomials and spherical harmonics via SciPy."""

from __future__ import annotations

import numpy as np
from scipy.special import eval_legendre, lpmv, sph_harm


def legendre_p_l(l: int, x: float) -> float:
    """Legendre polynomial P_l(x)."""
    return float(eval_legendre(l, float(x)))


def legendre_p_l_m(l: int, m: int, x: float) -> float:
    """Associated Legendre polynomial P_l^m(x) with Condon-Shortley phase."""
    return float(lpmv(m, l, float(x)))


def legendre_p(l: int, *args: float) -> float:
    """Generic Legendre polynomial dispatcher: (l, x) or (l, m, x)."""
    if len(args) == 1:
        return legendre_p_l(l, float(args[0]))
    if len(args) == 2:
        return legendre_p_l_m(l, int(args[0]), float(args[1]))
    raise ValueError("legendre_p takes 2 or 3 arguments")


def y_lm(l: int, m: int, theta: float, phi: float) -> complex:
    """Spherical harmonic Y_l^m(theta, phi) with polar theta in [0, pi], azimuthal phi in [0, 2pi]."""
    # SciPy sph_harm argument order is (m, l, azimuthal_phi, polar_theta)
    return complex(sph_harm(m, l, float(phi), float(theta)))


def y_lm_batch(l: int, m: int, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Vectorized spherical harmonic Y_l^m over arrays of (theta, phi)."""
    return sph_harm(m, l, phi, theta)
