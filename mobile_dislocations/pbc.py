"""Periodic boundary condition (PBC) geometry utilities for LAMMPS dumps."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .models import BoxBounds


def parse_box_bounds(lines: Sequence[str]) -> BoxBounds:
    """Extract orthorhombic box origin and lengths from LAMMPS dump lines."""
    for idx, line in enumerate(lines):
        if not line.startswith("ITEM: BOX BOUNDS"):
            continue
        if idx + 3 >= len(lines):
            raise ValueError("Incomplete ITEM: BOX BOUNDS section in dump file")

        lows: list[float] = []
        lengths: list[float] = []
        for axis in range(3):
            parts = lines[idx + 1 + axis].split()
            if len(parts) < 2:
                raise ValueError(f"Invalid BOX BOUNDS line: {lines[idx + 1 + axis]!r}")
            lo = float(parts[0])
            hi = float(parts[1])
            lows.append(lo)
            lengths.append(hi - lo)

        return BoxBounds(
            lows=(lows[0], lows[1], lows[2]),
            lengths=(lengths[0], lengths[1], lengths[2]),
        )

    raise ValueError("Missing ITEM: BOX BOUNDS section in dump file")


def convert_positions_to_cartesian(
    positions: np.ndarray,
    coord_names: tuple[str, str, str],
    box: BoxBounds,
) -> np.ndarray:
    """Convert scaled (xs/ys/zs) coordinates to Cartesian Angstroms in bulk."""
    result = np.asarray(positions, dtype=np.float64).copy()
    lows = box.lows
    lengths = box.lengths

    for axis, name in enumerate(coord_names):
        if name.endswith("s"):
            result[:, axis] = lows[axis] + result[:, axis] * lengths[axis]
    return result


def apply_minimum_image(
    deltas: np.ndarray,
    box_lengths: np.ndarray | tuple[float, float, float],
) -> np.ndarray:
    """Apply orthorhombic minimum-image convention to displacement vectors."""
    lengths = np.asarray(box_lengths, dtype=np.float64)
    return deltas - lengths * np.round(deltas / lengths)
