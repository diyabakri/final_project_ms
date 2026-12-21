"""Pure crystallographic rotation and lattice basis helpers."""

import numpy as np


def rotation_matrix(theta: float, phi: float, psi: float) -> np.ndarray:
    ct, st = np.cos(theta), np.sin(theta)
    cph, sph = np.cos(phi), np.sin(phi)
    cps, sps = np.cos(psi), np.sin(psi)
    return np.array(
        [
            [ct * cph, ct * sph, -st],
            [-sph * cps + st * sps * cph, cps * cph + st * sph * sps, sps * ct],
            [sps * sph + cps * st * cph, -sps * cph + cps * st * sph, ct * cps],
        ],
        dtype=np.float64,
    )


def basis_vectors(nbase: int, rot: np.ndarray) -> np.ndarray:
    a1, a2, a3 = rot[:, 0], rot[:, 1], rot[:, 2]
    if nbase == 4:  # FCC
        return np.array(
            [
                [0.0, 0.0, 0.0],
                0.5 * (a1 + a2),
                0.5 * (a1 + a3),
                0.5 * (a2 + a3),
            ],
            dtype=np.float64,
        )
    if nbase == 2:  # BCC
        return np.array([[0.0, 0.0, 0.0], 0.5 * (a1 + a2 + a3)], dtype=np.float64)
    return np.zeros((1, 3), dtype=np.float64)
