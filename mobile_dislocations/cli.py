"""Command-line interface for mobile dislocation detection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from .models import MobileDislocationConfig
from .pipeline import MobileDislocationPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mobile_dislocations",
        description=(
            "Detect mobile dislocations by comparing paired LAMMPS dump files. "
            "Adds columns: group, dx, dy, dz, displacement."
        ),
    )
    parser.add_argument(
        "folder",
        nargs="?",
        type=Path,
        help="Folder containing stp.dmp.d.processed.* / stp.dmp.processed.* pairs",
    )
    parser.add_argument("--initial-file", type=Path, help="Initial/reference dump file")
    parser.add_argument("--final-file", type=Path, help="Final dump file")
    parser.add_argument("--output-file", type=Path, help="Output annotated dump file")
    parser.add_argument(
        "--scan-gz-raw",
        action="store_true",
        help="Folder mode: scan stp.dmp.d.*.gz and stp.dmp.*.gz -> stp.dmp.group.*",
    )
    parser.add_argument("--r-min", type=float, default=0.8, help="Min displacement (A)")
    parser.add_argument("--r-max", type=float, default=5.0, help="Max displacement (A)")
    parser.add_argument("--cutoff", type=float, default=3.0, help="Neighbor cutoff D (A)")
    parser.add_argument(
        "--cos-theta-max",
        type=float,
        default=0.9,
        help="Minimum |cos(theta)| alignment threshold",
    )
    parser.add_argument("--min-atoms", type=int, default=6, help="Min atoms per cluster")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = MobileDislocationConfig(
        r_min=args.r_min,
        r_max=args.r_max,
        neighbor_cutoff=args.cutoff,
        cos_theta_max=args.cos_theta_max,
        min_atoms=args.min_atoms,
    )
    pipeline = MobileDislocationPipeline(
        config=config,
        reporter=lambda msg: print(msg, file=sys.stderr),
    )

    single_args = (args.initial_file, args.final_file, args.output_file)
    if any(value is not None for value in single_args):
        if not all(value is not None for value in single_args):
            parser.error(
                "Single-file mode requires --initial-file, --final-file, and --output-file"
            )
        pipeline.run_single(args.initial_file, args.final_file, args.output_file)
        return 0

    if args.folder is None:
        parser.error(
            "Provide a folder or use --initial-file, --final-file, and --output-file"
        )

    mode = "gz_raw_folder" if args.scan_gz_raw else "processed_folder"
    pipeline.run_folder(args.folder, mode=mode)
    return 0
