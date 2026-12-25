"""Domain models and value objects for mobile dislocation detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

ScanMode = Literal["single", "processed_folder", "gz_raw_folder"]


@dataclass(frozen=True, slots=True)
class BoxBounds:
    """Orthorhombic simulation box origin and lengths in Angstroms."""

    lows: tuple[float, float, float]
    lengths: tuple[float, float, float]

    def __post_init__(self) -> None:
        if any(length <= 0.0 for length in self.lengths):
            raise ValueError(f"Box lengths must be positive, got {self.lengths}")

    @property
    def lows_array(self) -> np.ndarray:
        return np.asarray(self.lows, dtype=np.float64)

    @property
    def lengths_array(self) -> np.ndarray:
        return np.asarray(self.lengths, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class MobileDislocationConfig:
    """Physics and clustering thresholds for mobile dislocation detection."""

    r_min: float = 0.8
    r_max: float = 5.0
    neighbor_cutoff: float = 3.0
    cos_theta_max: float = 0.9
    min_atoms: int = 6

    def __post_init__(self) -> None:
        if self.r_min < 0.0:
            raise ValueError(f"r_min must be non-negative, got {self.r_min}")
        if self.r_max <= self.r_min:
            raise ValueError(
                f"r_max ({self.r_max}) must be greater than r_min ({self.r_min})"
            )
        if self.neighbor_cutoff <= 0.0:
            raise ValueError(
                f"neighbor_cutoff must be positive, got {self.neighbor_cutoff}"
            )
        if not (0.0 <= self.cos_theta_max < 1.0):
            raise ValueError(
                f"cos_theta_max must be in [0, 1), got {self.cos_theta_max}"
            )
        if self.min_atoms < 1:
            raise ValueError(f"min_atoms must be >= 1, got {self.min_atoms}")


@dataclass(frozen=True, slots=True)
class DumpFrame:
    """Parsed LAMMPS dump frame with atom IDs and Cartesian positions sorted by ID."""

    atom_ids: np.ndarray
    positions: np.ndarray
    box: BoxBounds
    columns: tuple[str, ...]
    raw_lines: tuple[str, ...]
    atoms_header_index: int
    atoms_end_index: int
    atom_lines: tuple[str, ...]
    id_column_index: int


@dataclass(frozen=True, slots=True)
class MobileDislocationResult:
    """Per-atom clustering and displacement output for one frame pair."""

    group_ids: np.ndarray
    displacements: np.ndarray
    magnitudes: np.ndarray
    active_count: int
    dislocation_count: int
    atoms_per_dislocation: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PairSpec:
    """One initial/final/output dump triplet plus its cycle label."""

    cycle: str
    initial_path: Path
    final_path: Path
    output_path: Path


@dataclass(frozen=True, slots=True)
class CycleDislocationCount:
    """Summary counts for a single processed cycle."""

    cycle: str
    dislocation_count: int
    atoms_per_dislocation: tuple[int, ...]
    output_path: Path
