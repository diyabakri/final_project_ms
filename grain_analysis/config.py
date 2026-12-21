"""Immutable configuration value objects for grain analysis."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True, slots=True)
class GrainConfig:
    """Parameters for grain segmentation and cross-step tracking."""

    neighbor_cutoff: float = 3.0
    bulk_cnt_max: float = 3.0
    core_gb_fraction: float = 0.2
    shell_gb_fraction: float = 0.6
    min_atoms: int = 1000
    max_shift: float = 6.0
    size_tolerance: float = 0.2
    first_grain_id: int = 2


@dataclass(frozen=True, slots=True)
class DislocationConfig:
    """Parameters for dislocation clustering and cumulative tracking."""

    min_displacement: float = 0.7
    neighbor_cutoff: float = 3.0
    direction_alignment: float = 0.9
    max_delta_displacement: float = 20.0
    min_atoms: int = 4


@dataclass(frozen=True, slots=True)
class BoundaryConfig:
    """Parameters for grain boundary and triple junction topology analysis."""

    surface_gb_fraction: float = 0.2
    gb_cutoff: float = 10.0
    tj_interval: int = 10
    gb_interval: int = 20
    shape_interval: int = 60
    min_feature_atoms: int = 10


@dataclass(frozen=True, slots=True)
class MarkerConfig:
    """Parameters for optional periodic fiducial grid markers (bx, by, bz)."""

    enabled: bool = False
    spacing: float = 20.0
    band_width: float = 4.0


@dataclass(frozen=True, slots=True)
class AnalysisConfig:
    """Top-level pipeline configuration."""

    input_pattern: str = "stp.dmp.{step}"
    output_dir: Path = Path("output")
    start_step: int = 1
    end_step: int = 1
    resume: bool = False
    export_dump: bool = True
    export_pattern: str = "outputfile.{step}.dump"
    legacy_text_outputs: bool = True
    save_checkpoint: bool = True
    cnt_property: str = "c_cnt"
    grain: GrainConfig = field(default_factory=GrainConfig)
    dislocation: DislocationConfig = field(default_factory=DislocationConfig)
    boundary: BoundaryConfig = field(default_factory=BoundaryConfig)
    marker: MarkerConfig = field(default_factory=MarkerConfig)
