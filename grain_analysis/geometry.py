"""Periodic simulation box geometry utilities."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True, slots=True)
class SimulationBox:
    """Orthorhombic periodic simulation box lengths."""

    lx: float
    ly: float
    lz: float

    @classmethod
    def from_cell_matrix(cls, matrix: np.ndarray) -> "SimulationBox":
        return cls(
            lx=float(matrix[0, 0]),
            ly=float(matrix[1, 1]),
            lz=float(matrix[2, 2]),
        )

    @property
    def lengths(self) -> np.ndarray:
        return np.array([self.lx, self.ly, self.lz], dtype=np.float64)


def periodic_distances(
    positions: np.ndarray,
    target: np.ndarray,
    box: SimulationBox,
) -> np.ndarray:
    """Compute minimum-image Euclidean distances from target to all positions."""
    if positions.shape[0] == 0:
        return np.empty(0, dtype=np.float64)

    delta = np.abs(positions - target)
    lengths = box.lengths
    delta = np.minimum(delta, lengths - delta)
    return np.sqrt(np.einsum("ij,ij->i", delta, delta))


def periodic_center_of_mass(coords: np.ndarray, box_length: float) -> float:
    """Compute center of mass along one periodic axis without division by zero.

    Unwraps coordinates that straddle the +/- box_length/2 boundary, matching
    the convention of the legacy calc_grain_up routine safely.
    """
    if coords.size == 0:
        return 0.0

    half = box_length * 0.5
    c_min = float(coords.min())
    c_max = float(coords.max())
    if c_min < 0.0 and c_max > 0.0 and abs(c_max - half) < 10.0:
        shifted = np.where(coords < 0.0, coords + box_length, coords)
        com = float(shifted.mean())
    else:
        com = float(coords.mean())

    if abs(com) > half:
        com -= np.copysign(half, com)
    return float(com)


def periodic_max_diameter(
    positions: np.ndarray,
    box: SimulationBox,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return maximum pairwise periodic distance and the two endpoint coordinates."""
    n = positions.shape[0]
    if n == 0:
        zero = np.zeros(3, dtype=np.float64)
        return 0.0, zero, zero
    if n == 1:
        p = positions[0].copy()
        return 0.0, p, p

    lengths = box.lengths
    diff = np.abs(positions[:, None, :] - positions[None, :, :])
    diff = np.minimum(diff, lengths - diff)
    sq_dist = np.einsum("ijk,ijk->ij", diff, diff)
    flat_idx = int(np.argmax(sq_dist))
    i, j = divmod(flat_idx, n)
    return float(np.sqrt(sq_dist[i, j])), positions[i].copy(), positions[j].copy()
