"""Command-line interface for grain_analysis."""

import argparse
from pathlib import Path
from typing import Sequence

from grain_analysis.config import (
    AnalysisConfig,
    BoundaryConfig,
    DislocationConfig,
    GrainConfig,
    MarkerConfig,
)
from grain_analysis.pipeline import run_analysis


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grain_analysis",
        description="High-performance grain, dislocation, and grain-boundary analysis for LAMMPS dumps.",
    )
    parser.add_argument(
        "--input",
        default="stp.dmp.{step}",
        help="Input dump filename pattern containing {step} (default: stp.dmp.{step}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory for all outputs and checkpoints (default: ./output).",
    )
    parser.add_argument("--start", type=int, default=1, help="First dump step index (default: 1).")
    parser.add_argument("--end", type=int, default=1, help="Last dump step index inclusive (default: 1).")
    parser.add_argument("--resume", action="store_true", help="Resume state from checkpoint_state.npz.")
    parser.add_argument("--no-export-dump", action="store_true", help="Skip writing outputfile.<step>.dump.")
    parser.add_argument(
        "--no-legacy-text",
        action="store_true",
        help="Skip writing legacy text files (clusters, tot_dislocation, etc.).",
    )
    parser.add_argument("--enable-markers", action="store_true", help="Enable periodic bx/by/bz markers.")
    parser.add_argument("--cnt-property", default="c_cnt", help="Particle property name for coordination/GB flag.")

    # Grain parameters
    g = parser.add_argument_group("grain segmentation")
    g.add_argument("--grain-cutoff", type=float, default=3.0)
    g.add_argument("--bulk-cnt-max", type=float, default=3.0)
    g.add_argument("--core-gb-fraction", type=float, default=0.2)
    g.add_argument("--shell-gb-fraction", type=float, default=0.6)
    g.add_argument("--min-grain-atoms", type=int, default=1000)
    g.add_argument("--max-grain-shift", type=float, default=6.0)
    g.add_argument("--grain-size-tolerance", type=float, default=0.2)

    # Dislocation parameters
    d = parser.add_argument_group("dislocations")
    d.add_argument("--min-displacement", type=float, default=0.7)
    d.add_argument("--disloc-cutoff", type=float, default=3.0)
    d.add_argument("--direction-alignment", type=float, default=0.9)
    d.add_argument("--max-delta-disp", type=float, default=20.0)
    d.add_argument("--min-disloc-atoms", type=int, default=4)

    # Boundary parameters
    b = parser.add_argument_group("boundaries")
    b.add_argument("--surface-gb-fraction", type=float, default=0.2)
    b.add_argument("--gb-cutoff", type=float, default=10.0)
    b.add_argument("--tj-interval", type=int, default=10)
    b.add_argument("--gb-interval", type=int, default=20)
    b.add_argument("--shape-interval", type=int, default=60)
    return parser


def config_from_args(args: argparse.Namespace) -> AnalysisConfig:
    return AnalysisConfig(
        input_pattern=args.input,
        output_dir=args.output_dir,
        start_step=args.start,
        end_step=args.end,
        resume=args.resume,
        export_dump=not args.no_export_dump,
        legacy_text_outputs=not args.no_legacy_text,
        cnt_property=args.cnt_property,
        grain=GrainConfig(
            neighbor_cutoff=args.grain_cutoff,
            bulk_cnt_max=args.bulk_cnt_max,
            core_gb_fraction=args.core_gb_fraction,
            shell_gb_fraction=args.shell_gb_fraction,
            min_atoms=args.min_grain_atoms,
            max_shift=args.max_grain_shift,
            size_tolerance=args.grain_size_tolerance,
        ),
        dislocation=DislocationConfig(
            min_displacement=args.min_displacement,
            neighbor_cutoff=args.disloc_cutoff,
            direction_alignment=args.direction_alignment,
            max_delta_displacement=args.max_delta_disp,
            min_atoms=args.min_disloc_atoms,
        ),
        boundary=BoundaryConfig(
            surface_gb_fraction=args.surface_gb_fraction,
            gb_cutoff=args.gb_cutoff,
            tj_interval=args.tj_interval,
            gb_interval=args.gb_interval,
            shape_interval=args.shape_interval,
        ),
        marker=MarkerConfig(enabled=args.enable_markers),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = config_from_args(args)
    summaries = run_analysis(config)
    for s in summaries:
        print(
            f"step={s.step} atoms={s.n_atoms} grains={s.n_grains} "
            f"dislocations={s.n_dislocation_clusters} "
            f"gbs={s.n_grain_boundaries} tjs={s.n_triple_junctions}"
        )
    return 0
