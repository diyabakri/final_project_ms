"""Optional periodic fiducial grid markers (bx, by, bz)."""

import numpy as np

from grain_analysis.config import MarkerConfig


class FiducialMarkerAnalyzer:
    """Marks atoms belonging to periodic spatial bands defined on the first step."""

    AXES = (("bx", 0), ("by", 1), ("bz", 2))

    def __init__(self, config: MarkerConfig) -> None:
        self._cfg = config

    def compute(
        self,
        particle_ids: np.ndarray,
        positions: np.ndarray,
        marker_ids: dict[str, np.ndarray] | None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Return (per_atom_flags, updated_marker_ids)."""
        stored = dict(marker_ids) if marker_ids else {}
        flags: dict[str, np.ndarray] = {}

        for name, axis in self.AXES:
            if name not in stored:
                mod = np.fmod(np.abs(positions[:, axis]), self._cfg.spacing)
                stored[name] = particle_ids[mod < self._cfg.band_width].copy()
            mask = np.isin(particle_ids, stored[name])
            arr = np.zeros(particle_ids.shape[0], dtype=np.float64)
            arr[mask] = 1.0
            flags[name] = arr

        return flags, stored
