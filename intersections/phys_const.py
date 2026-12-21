"""Physical and numeric constants."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PhysicalConstants:
    """Immutable container for physical constants."""

    boltzman: float = 1.38066e-16   # [erg/K]
    avogadro: float = 6.02205e23    # [1/mol]
    ev2erg: float = 1.60219e-12     # [erg/eV]
    mass_fe: float = 55.845         # Iron (Fe)


CONSTANTS = PhysicalConstants()

# Module-level compatibility exports
boltzman: float = CONSTANTS.boltzman
avogadro: float = CONSTANTS.avogadro
ev2erg: float = CONSTANTS.ev2erg
mass_fe: float = CONSTANTS.mass_fe

one: float = 1.0
two: float = 2.0
three: float = 3.0
half: float = 0.5
