"""Global runtime configuration and mathematical constants."""

from __future__ import annotations

import math

# Run-time flags (mutable module-level state for API compatibility)
debugmode: bool = False
dumpmode: bool = False
velocities: bool = False
z_bool: bool = False

# Mathematical constants
pi: float = math.pi
rad2deg: float = 180.0 / pi
deg2rad: float = pi / 180.0

# Configuration
maxntypes: int = 5

# Mutable run-time parameter
power: float = 0.0
