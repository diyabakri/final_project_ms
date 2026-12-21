"""Shape-reusing NumPy array allocation helpers."""

from __future__ import annotations

import numpy as np


def _realloc_typed(x: np.ndarray | None, shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    if x is not None and x.shape == shape and x.dtype == dtype:
        return x
    return np.empty(shape, dtype=dtype)


def realloc(x: np.ndarray | None, *shape: int) -> np.ndarray:
    """Reuse array if shape matches; otherwise allocate a new array."""
    dtype = x.dtype if x is not None else np.dtype(np.float32)
    return _realloc_typed(x, tuple(shape), dtype)


def realloc_r1d(x: np.ndarray | None, nx: int) -> np.ndarray:
    return _realloc_typed(x, (nx,), np.dtype(np.float32))


def realloc_r2d(x: np.ndarray | None, nx: int, ny: int) -> np.ndarray:
    return _realloc_typed(x, (nx, ny), np.dtype(np.float32))


def realloc_r3d(x: np.ndarray | None, nx: int, ny: int, nz: int) -> np.ndarray:
    return _realloc_typed(x, (nx, ny, nz), np.dtype(np.float32))


def realloc_i1d(x: np.ndarray | None, nx: int) -> np.ndarray:
    return _realloc_typed(x, (nx,), np.dtype(np.int32))


def realloc_i2d(x: np.ndarray | None, nx: int, ny: int) -> np.ndarray:
    return _realloc_typed(x, (nx, ny), np.dtype(np.int32))


def realloc_i3d(x: np.ndarray | None, nx: int, ny: int, nz: int) -> np.ndarray:
    return _realloc_typed(x, (nx, ny, nz), np.dtype(np.int32))
