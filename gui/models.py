"""Immutable job models, validation, and pure builders for the 3 pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from grain_analysis.config import (
    AnalysisConfig,
    BoundaryConfig,
    GrainConfig,
    MarkerConfig,
)
from mobile_dislocations.models import MobileDislocationConfig, ScanMode
from polycrystal.models import PolycrystalConfig


class ValidationError(ValueError):
    """Raised when user-supplied stage parameters fail validation."""


@dataclass(frozen=True, slots=True)
class PolycrystalJob:
    a0: float = 3.3
    d: float = 80.0
    d_per: float = 0.0
    n_lat_grains: int = 2
    key_seed: int = 2
    nbase: int = 2
    mode_per_clr: int = 2
    seed: int = 12345
    max_grains: int | None = None
    output_dir: Path = Path("output/polycrystal")


@dataclass(frozen=True, slots=True)
class IntersectionsJob:
    input_file: Path = Path("")
    output_dir: Path = Path("output/intersections")
    rcell: float = 4.0
    n_interstitials: int = 2
    r_interstitial: float = 0.9
    n_vacancies: int = 2
    cnt_max: float = 4.0
    pbc: tuple[bool, bool, bool] = (True, True, True)
    disable_velocities: bool = False
    dump_mode: bool = False
    debug: bool = False


@dataclass(frozen=True, slots=True)
class GrainAnalysisJob:
    mode: str = "files"  # "files" or "pattern"
    input_files: tuple[Path, ...] = ()
    input_pattern: str = "stp.dmp.{step}"
    start_step: int = 1
    end_step: int = 1
    resume: bool = False
    output_dir: Path = Path("output/grain_analysis")
    cnt_property: str = "c_cnt"
    grain_cutoff: float = 3.0
    bulk_cnt_max: float = 3.0
    min_atoms: int = 1000
    gb_cutoff: float = 10.0
    export_dump: bool = True
    legacy_text_outputs: bool = True
    enable_markers: bool = False


def build_polycrystal_config(job: PolycrystalJob) -> PolycrystalConfig:
    if job.a0 <= 0:
        raise ValidationError("Lattice constant a0 must be greater than 0.")
    if job.d <= 0:
        raise ValidationError("Grain diameter d must be greater than 0.")
    if job.d_per < 0:
        raise ValidationError("Precipitate diameter d_per cannot be negative.")
    if job.n_lat_grains < 1:
        raise ValidationError("Lattice grains count must be at least 1.")
    if job.key_seed not in (1, 2, 3):
        raise ValidationError("Seed strategy must be 1 (Random), 2 (FCC+noise), or 3 (BCC+noise).")
    if job.nbase not in (1, 2, 4):
        raise ValidationError("Crystal structure must be 1 (SC), 2 (BCC), or 4 (FCC).")
    if job.max_grains is not None and job.max_grains < 1:
        raise ValidationError("Max grains must be at least 1.")

    return PolycrystalConfig(
        a0=job.a0,
        a02=job.a0,
        ab0=job.a0,
        d=job.d,
        d_per=job.d_per,
        key_seed=job.key_seed,
        n_lat_grains=job.n_lat_grains,
        mode_per_clr=job.mode_per_clr,
        nbase=job.nbase,
        seed=job.seed,
        max_grains=job.max_grains,
        output_dir=Path(job.output_dir),
    )


def build_intersections_argv(job: IntersectionsJob) -> list[str]:
    if not str(job.input_file).strip() or not Path(job.input_file).is_file():
        raise ValidationError(f"Input file not found: {job.input_file}")
    resolved_input = Path(job.input_file).resolve()
    if job.rcell <= 0:
        raise ValidationError("Cell cutoff rcell must be greater than 0.")
    if job.n_interstitials < 0 or job.n_vacancies < 0:
        raise ValidationError("Interstitial and vacancy counts cannot be negative.")
    if job.n_interstitials > 0 and job.r_interstitial <= 0:
        raise ValidationError("Interstitial radius r_i must be greater than 0.")

    argv: list[str] = [str(resolved_input), "rcell", str(job.rcell)]
    argv.extend(["pbc", *(("1" if flag else "0") for flag in job.pbc)])

    if job.disable_velocities:
        argv.append("v")
    if job.n_interstitials > 0:
        argv.extend(["addi", str(job.n_interstitials), str(job.r_interstitial)])
    if job.n_vacancies > 0:
        argv.extend(["addv", str(job.n_vacancies)])

    argv.extend(["cnt_max", str(job.cnt_max)])
    if job.dump_mode:
        argv.append("dmp")
    if job.debug:
        argv.append("d")
    return argv


def _escape_format_path(path: Path) -> str:
    return str(path).replace("{", "{{").replace("}", "}}")


def build_grain_analysis_configs(job: GrainAnalysisJob) -> list[AnalysisConfig]:
    if job.grain_cutoff <= 0 or job.gb_cutoff <= 0:
        raise ValidationError("Cutoff radii must be greater than 0.")
    if job.min_atoms < 1:
        raise ValidationError("Minimum grain atoms must be at least 1.")

    grain_cfg = GrainConfig(
        neighbor_cutoff=job.grain_cutoff,
        bulk_cnt_max=job.bulk_cnt_max,
        min_atoms=job.min_atoms,
    )
    boundary_cfg = BoundaryConfig(gb_cutoff=job.gb_cutoff)
    marker_cfg = MarkerConfig(enabled=job.enable_markers)

    if job.mode == "files":
        if not job.input_files:
            raise ValidationError("Add at least one input atom/dump file for Grain Analysis.")
        missing = [str(p) for p in job.input_files if not Path(p).is_file()]
        if missing:
            raise ValidationError(f"Input file not found: {missing[0]}")

        configs: list[AnalysisConfig] = []
        for idx, file_path in enumerate(job.input_files, start=1):
            configs.append(
                AnalysisConfig(
                    input_pattern=_escape_format_path(Path(file_path)),
                    output_dir=Path(job.output_dir),
                    start_step=idx,
                    end_step=idx,
                    resume=(idx > 1),
                    export_dump=job.export_dump,
                    legacy_text_outputs=job.legacy_text_outputs,
                    save_checkpoint=True,
                    cnt_property=job.cnt_property,
                    grain=grain_cfg,
                    boundary=boundary_cfg,
                    marker=marker_cfg,
                )
            )
        return configs

    if job.mode == "pattern":
        if not job.input_pattern.strip():
            raise ValidationError("Input pattern cannot be empty.")
        if job.start_step < 0 or job.end_step < job.start_step:
            raise ValidationError("End step must be greater than or equal to start step.")
        return [
            AnalysisConfig(
                input_pattern=job.input_pattern.strip(),
                output_dir=Path(job.output_dir),
                start_step=job.start_step,
                end_step=job.end_step,
                resume=job.resume,
                export_dump=job.export_dump,
                legacy_text_outputs=job.legacy_text_outputs,
                save_checkpoint=True,
                cnt_property=job.cnt_property,
                grain=grain_cfg,
                boundary=boundary_cfg,
                marker=marker_cfg,
            )
        ]

    raise ValidationError(f"Unknown input mode: {job.mode}")


@dataclass(frozen=True, slots=True)
class MobileDislocationJob:
    mode: ScanMode = "single"
    initial_file: Path = Path("")
    final_file: Path = Path("")
    output_file: Path = Path("output/mobile_dislocations/stp.dmp.group.out")
    folder: Path = Path("")
    r_min: float = 0.8
    r_max: float = 5.0
    neighbor_cutoff: float = 3.0
    cos_theta_max: float = 0.9
    min_atoms: int = 6


def build_mobile_dislocation_config(job: MobileDislocationJob) -> MobileDislocationConfig:
    try:
        config = MobileDislocationConfig(
            r_min=job.r_min,
            r_max=job.r_max,
            neighbor_cutoff=job.neighbor_cutoff,
            cos_theta_max=job.cos_theta_max,
            min_atoms=job.min_atoms,
        )
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc

    if job.mode == "single":
        if not str(job.initial_file).strip() or not Path(job.initial_file).is_file():
            raise ValidationError(f"Initial dump file not found: {job.initial_file}")
        if not str(job.final_file).strip() or not Path(job.final_file).is_file():
            raise ValidationError(f"Final dump file not found: {job.final_file}")
        if not str(job.output_file).strip():
            raise ValidationError("Output dump file path cannot be empty.")
        return config

    if job.mode in ("processed_folder", "gz_raw_folder"):
        if not str(job.folder).strip() or not Path(job.folder).is_dir():
            raise ValidationError(f"Dump folder not found: {job.folder}")
        return config

    raise ValidationError(f"Unknown scan mode: {job.mode}")
