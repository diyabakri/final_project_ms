"""Vectorized 3-D geometric and linear algebra helpers."""

from __future__ import annotations

import math
import numpy as np

_TWO_PI: float = 2.0 * math.pi


def xyz2pol(v: np.ndarray) -> np.ndarray:
    """Convert Cartesian (x, y, z) to spherical-polar (r, theta, phi)."""
    arr = np.asarray(v, dtype=np.float64)
    x, y, z = float(arr[0]), float(arr[1]), float(arr[2])
    rxy = math.hypot(x, y)
    r = math.hypot(rxy, z)
    theta = math.atan2(rxy, z)
    phi = math.atan2(y, x)
    if phi < 0.0:
        phi += _TWO_PI
    return np.array([r, theta, phi], dtype=np.float32)


def xyz2pol_batch(vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Cartesian (..., 3) -> (r, theta, phi) in float64."""
    arr = np.asarray(vecs, dtype=np.float64)
    x = arr[..., 0]
    y = arr[..., 1]
    z = arr[..., 2]
    rxy = np.hypot(x, y)
    r = np.hypot(rxy, z)
    theta = np.arctan2(rxy, z)
    phi = np.arctan2(y, x)
    phi = np.where(phi < 0.0, phi + _TWO_PI, phi)
    return r, theta, phi


def v_len(v: np.ndarray) -> float:
    """Return Euclidean norm of a 3-D vector."""
    arr = np.asarray(v, dtype=np.float64)
    return float(math.sqrt(arr[0] * arr[0] + arr[1] * arr[1] + arr[2] * arr[2]))


def v_len_batch(vecs: np.ndarray) -> np.ndarray:
    """Return Euclidean norms along the last axis of vecs."""
    return np.linalg.norm(vecs, axis=-1)


def v_matmult(m: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Multiply 3x3 matrix m by vector v using Fortran column-major semantics (v @ m)."""
    return (np.asarray(v, dtype=np.float32) @ np.asarray(m, dtype=np.float32)).astype(np.float32)


def M33INV(A: np.ndarray) -> np.ndarray:
    """Compute the inverse of a 3x3 matrix; return zeros if |det| <= 1e-10."""
    mat = np.asarray(A, dtype=np.float64)
    det = float(np.linalg.det(mat))
    if abs(det) <= 1.0e-10:
        return np.zeros((3, 3), dtype=np.float32)
    return np.linalg.inv(mat).astype(np.float32)
