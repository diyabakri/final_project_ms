"""LAPACK-accelerated 3x3 symmetric eigensolvers (single and batched)."""

from __future__ import annotations

import numpy as np


def _solve_symmetric_3x3(
    ain: np.ndarray,
    w_out: np.ndarray,
    v_out: np.ndarray,
    dtype: np.dtype,
) -> None:
    mat = np.asarray(ain, dtype=np.float64)
    if mat.shape != (3, 3):
        raise ValueError(f"wrong dim in eigen3x3: expected (3, 3), got {mat.shape}")
    if w_out.shape[0] != 3:
        raise ValueError(f"wrong eigenvalue buffer shape: {w_out.shape}")

    # Upper-triangular symmetry matches both original Jacobi routines
    vals, vecs = np.linalg.eigh(mat, UPLO="U")
    # Descending eigenvalue order
    w_out[:] = vals[::-1].astype(dtype, copy=False)
    v_out[:] = vecs[:, ::-1].astype(dtype, copy=False)


def get_eigen3x3(Ain: np.ndarray, W: np.ndarray, V: np.ndarray) -> None:
    """Compute descending eigenvalues W and eigenvectors V (columns) in float32."""
    _solve_symmetric_3x3(Ain, W, V, np.dtype(np.float32))


def get_eigen3x3b(Ain: np.ndarray, W: np.ndarray, Q: np.ndarray) -> None:
    """Compute descending eigenvalues W and eigenvectors Q (columns) in float64."""
    _solve_symmetric_3x3(Ain, W, Q, np.dtype(np.float64))


def get_eigen3x3_batch(mats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Batched eigensolver for (N, 3, 3) symmetric matrices.

    Returns (eigenvalues (N, 3) descending, eigenvectors (N, 3, 3) with columns).
    """
    vals, vecs = np.linalg.eigh(np.asarray(mats, dtype=np.float64), UPLO="U")
    return vals[:, ::-1].astype(np.float32), vecs[:, :, ::-1].astype(np.float32)
