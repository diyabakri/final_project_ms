"""C-speed sorting with optional lock-step companion arrays."""

from __future__ import annotations

from typing import Optional
import numpy as np


def quick_sort(
    lst: np.ndarray,
    orderi: Optional[np.ndarray] = None,
    orderr: Optional[np.ndarray] = None,
) -> None:
    """Sort lst ascending in-place using NumPy C-level argsort.

    Companion arrays orderi and orderr are permuted in lock-step with lst.
    """
    if lst.size <= 1:
        return

    idx = np.argsort(lst, kind="quicksort")
    lst[:] = lst[idx]
    if orderi is not None:
        orderi[:] = orderi[idx]
    if orderr is not None:
        orderr[:] = orderr[idx]
