"""Pipeline orchestration for single-pair and folder mobile dislocation scans."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .detector import MobileDislocationDetector
from .dump_io import (
    infer_cycle_from_filename,
    read_dump,
    write_annotated_dump,
    write_dislocation_counts,
)
from .models import (
    CycleDislocationCount,
    MobileDislocationConfig,
    PairSpec,
    ScanMode,
)


def discover_dump_pairs(
    folder: Path,
    mode: ScanMode,
    reporter: Callable[[str], None] = print,
) -> list[PairSpec]:
    """Discover initial/final dump file pairs in a folder for the selected scan mode."""
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")

    if mode == "gz_raw_folder":
        return _discover_gz_raw_pairs(folder, reporter)
    if mode == "processed_folder":
        return _discover_processed_pairs(folder, reporter)
    raise ValueError(f"Unsupported folder scan mode: {mode}")


def _discover_gz_raw_pairs(
    folder: Path,
    reporter: Callable[[str], None],
) -> list[PairSpec]:
    pairs: list[PairSpec] = []
    prefix = "stp.dmp.d."
    for d_path in sorted(folder.glob("stp.dmp.d.*.gz")):
        base_name = d_path.name[:-3]
        if not base_name.startswith(prefix):
            continue
        frame_num = base_name[len(prefix) :]
        if not frame_num:
            continue

        final_path = folder / f"stp.dmp.{frame_num}.gz"
        if not final_path.exists():
            reporter(f"Warning: no matching stp.dmp.{frame_num}.gz for {d_path}")
            continue

        pairs.append(
            PairSpec(
                cycle=frame_num,
                initial_path=d_path,
                final_path=final_path,
                output_path=folder / f"stp.dmp.group.{frame_num}",
            )
        )
    return pairs


def _discover_processed_pairs(
    folder: Path,
    reporter: Callable[[str], None],
) -> list[PairSpec]:
    pairs: list[PairSpec] = []
    for d_path in sorted(folder.glob("stp.dmp.d.processed.*")):
        base_name = d_path.name[:-3] if d_path.name.endswith(".gz") else d_path.name
        parts = base_name.split(".")
        if len(parts) < 3:
            continue
        frame_num = parts[-1]

        processed_path = folder / f"stp.dmp.processed.{frame_num}"
        if not processed_path.exists():
            gz_path = folder / f"stp.dmp.processed.{frame_num}.gz"
            if not gz_path.exists():
                reporter(
                    f"Warning: no matching stp.dmp.processed.{frame_num}* for {d_path}"
                )
                continue
            processed_path = gz_path

        pairs.append(
            PairSpec(
                cycle=frame_num,
                initial_path=d_path,
                final_path=processed_path,
                output_path=processed_path,
            )
        )
    return pairs


class MobileDislocationPipeline:
    """Coordinates dump reading, dislocation clustering, and report output."""

    def __init__(
        self,
        config: MobileDislocationConfig | None = None,
        detector: MobileDislocationDetector | None = None,
        reporter: Callable[[str], None] = print,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> None:
        self._detector = detector or MobileDislocationDetector(config)
        self._report = reporter
        self._is_cancelled = is_cancelled or (lambda: False)

    def process_pair(self, pair: PairSpec) -> CycleDislocationCount:
        """Compare one initial/final dump pair and write annotated dump output."""
        if not pair.initial_path.exists():
            raise FileNotFoundError(f"Initial file not found: {pair.initial_path}")
        if not pair.final_path.exists():
            raise FileNotFoundError(f"Final file not found: {pair.final_path}")

        self._report(
            f"Processing {pair.final_path.name} against {pair.initial_path.name}..."
        )
        old_frame = read_dump(pair.initial_path)
        new_frame = read_dump(pair.final_path)

        if old_frame.atom_ids.shape != new_frame.atom_ids.shape or not np.array_equal(
            old_frame.atom_ids, new_frame.atom_ids
        ):
            raise ValueError(
                "Atom IDs differ between old and new dumps; "
                "cannot compute one-to-one displacement"
            )

        if not np.allclose(
            old_frame.box.lengths_array,
            new_frame.box.lengths_array,
            rtol=1e-10,
            atol=1e-12,
        ):
            self._report(
                "Warning: old/new box lengths differ; "
                "using final-frame box lengths for PBC displacement."
            )

        result = self._detector.detect(
            old_positions=old_frame.positions,
            new_positions=new_frame.positions,
            box=new_frame.box,
        )
        cfg = self._detector.config
        self._report(
            f"Atoms with movement between {cfg.r_min} and {cfg.r_max}: {result.active_count}"
        )

        write_annotated_dump(new_frame, result, pair.output_path)
        self._report(
            f"Wrote {pair.output_path} "
            f"(mobile dislocations={result.dislocation_count})"
        )

        return CycleDislocationCount(
            cycle=pair.cycle,
            dislocation_count=result.dislocation_count,
            atoms_per_dislocation=result.atoms_per_dislocation,
            output_path=pair.output_path,
        )

    def run_pairs(
        self,
        pairs: Sequence[PairSpec],
        counts_output_path: Path,
    ) -> list[CycleDislocationCount]:
        """Process a sequence of dump pairs and write moving_dislocations_count.txt."""
        results: list[CycleDislocationCount] = []
        for pair in pairs:
            if self._is_cancelled():
                raise RuntimeError("Cancelled by user.")
            results.append(self.process_pair(pair))

        write_dislocation_counts(counts_output_path, results)
        self._report(f"Wrote summary counts to {counts_output_path}")
        return results

    def run_single(
        self,
        initial_file: Path,
        final_file: Path,
        output_file: Path,
    ) -> list[CycleDislocationCount]:
        """Run single-pair comparison mode."""
        pair = PairSpec(
            cycle=infer_cycle_from_filename(final_file),
            initial_path=initial_file,
            final_path=final_file,
            output_path=output_file,
        )
        counts_path = output_file.parent / "moving_dislocations_count.txt"
        return self.run_pairs([pair], counts_path)

    def run_folder(
        self,
        folder: Path,
        mode: ScanMode = "processed_folder",
    ) -> list[CycleDislocationCount]:
        """Run folder scan mode for processed or raw .gz dump pairs."""
        pairs = discover_dump_pairs(folder, mode, reporter=self._report)
        if not pairs:
            self._report(f"No matching dump pairs found in {folder}")
            return []
        counts_path = folder / "moving_dislocations_count.txt"
        return self.run_pairs(pairs, counts_path)
