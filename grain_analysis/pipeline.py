"""OVITO-backed coordinator pipeline for multi-step grain & dislocation analysis."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from grain_analysis.boundaries import BoundaryTopologyAnalyzer, BoundaryTopologyResult
from grain_analysis.config import AnalysisConfig
from grain_analysis.dislocations import DislocationAnalyzer, DislocationResult, DislocationState
from grain_analysis.geometry import SimulationBox
from grain_analysis.grains import (
    GrainHistory,
    GrainRecord,
    GrainSegmenter,
    GrainTracker,
)
from grain_analysis.io_store import CheckpointState, LegacyTextWriter, StateStore
from grain_analysis.markers import FiducialMarkerAnalyzer


@dataclass(slots=True)
class StepSummary:
    """High-level summary returned for each processed dump step."""

    step: int
    n_atoms: int
    n_grains: int
    n_dislocation_clusters: int
    n_grain_boundaries: int
    n_triple_junctions: int


class GrainAnalysisPipeline:
    """Orchestrates grain segmentation, dislocation clustering, and GB topology."""

    BASE_EXPORT_COLUMNS = [
        "Particle Identifier",
        "Particle Type",
        "Position.X",
        "Position.Y",
        "Position.Z",
        "c_cnt",
        "cluster",
        "gban",
        "group",
        "totgroup",
    ]

    def __init__(self, config: AnalysisConfig) -> None:
        self._cfg = config
        self._segmenter = GrainSegmenter(config.grain)
        self._tracker = GrainTracker(config.grain)
        self._disloc = DislocationAnalyzer(config.dislocation)
        self._boundary = BoundaryTopologyAnalyzer(config.boundary)
        self._markers = FiducialMarkerAnalyzer(config.marker)
        self._store = StateStore(config.output_dir)
        self._text_writer = (
            LegacyTextWriter(config.output_dir, config.boundary)
            if config.legacy_text_outputs
            else None
        )

        self._grain_history: GrainHistory | None = None
        self._max_original_grain_id: int = 0
        self._disloc_state: DislocationState | None = None
        self._gb_signatures: np.ndarray | None = None
        self._tj_signatures: np.ndarray | None = None
        self._marker_ids: dict[str, np.ndarray] = {}

    def run(self) -> list[StepSummary]:
        """Run analysis across [start_step .. end_step]."""
        from ovito.io import export_file, import_file
        from ovito.modifiers import CalculateDisplacementsModifier

        self._cfg.output_dir.mkdir(parents=True, exist_ok=True)
        if self._cfg.resume and self._store.exists():
            self._load_checkpoint()

        summaries: list[StepSummary] = []
        for step in range(self._cfg.start_step, self._cfg.end_step + 1):
            input_path = self._cfg.input_pattern.format(step=step)
            pipeline = import_file(input_path, multiple_frames=True)
            pipeline.modifiers.append(CalculateDisplacementsModifier())

            step_summary_holder: list[StepSummary] = []
            is_first = step == self._cfg.start_step and not self._cfg.resume

            def _analyze_frame(frame: int, data) -> None:
                summary = self._process_ovito_frame(step, is_first, data)
                step_summary_holder.append(summary)

            pipeline.modifiers.append(_analyze_frame)

            if self._cfg.export_dump:
                cols = self._export_columns()
                out_path = self._cfg.output_dir / self._cfg.export_pattern.format(step=step)
                export_file(
                    pipeline,
                    str(out_path),
                    "lammps/dump",
                    columns=cols,
                    multiple_frames=True,
                )
            else:
                for frame_idx in range(pipeline.source.num_frames):
                    pipeline.compute(frame_idx)

            if self._cfg.save_checkpoint:
                self._save_checkpoint()

            summaries.extend(step_summary_holder)

        return summaries

    def _export_columns(self) -> list[str]:
        cols = list(self.BASE_EXPORT_COLUMNS)
        cols[5] = self._cfg.cnt_property
        if self._cfg.marker.enabled:
            cols.extend(["bx", "by", "bz"])
        return cols

    def _process_ovito_frame(self, step: int, is_first: bool, data) -> StepSummary:
        from ovito.data import CutoffNeighborFinder

        pids = np.asarray(data.particles["Particle Identifier"], dtype=np.int64)
        positions = np.asarray(data.particles["Position"], dtype=np.float64)
        c_cnt = np.asarray(data.particles[self._cfg.cnt_property], dtype=np.float64)
        displacements = np.asarray(data.particles["Displacement"], dtype=np.float64)
        box = SimulationBox.from_cell_matrix(np.asarray(data.cell.matrix))

        # Stage 1: Neighbor graph + grain segmentation & tracking
        grain_finder = CutoffNeighborFinder(self._cfg.grain.neighbor_cutoff, data)
        grain_pairs = grain_finder.find_all()[0]

        seg = self._segmenter.segment(positions, c_cnt, grain_pairs, box)
        tracked_atom_gids, tracked_grains = self._track_grains(
            seg.cluster_ids, seg.grains, is_first, box
        )

        # Stage 2: Dislocation clustering (reuse pairs if cutoff matches)
        if self._cfg.dislocation.neighbor_cutoff == self._cfg.grain.neighbor_cutoff:
            disloc_pairs = grain_pairs
        else:
            mags = np.linalg.norm(displacements, axis=1)
            active = np.flatnonzero(mags > self._cfg.dislocation.min_displacement)
            if active.size > 0:
                d_finder = CutoffNeighborFinder(
                    self._cfg.dislocation.neighbor_cutoff, data
                )
                disloc_pairs = d_finder.find_all(indices=active)[0]
            else:
                disloc_pairs = np.empty((0, 2), dtype=np.intp)

        disloc_res = self._disloc.analyze(
            particle_ids=pids,
            positions=positions,
            displacements=displacements,
            c_cnt=c_cnt,
            neighbor_pairs=disloc_pairs,
            box=box,
            state=self._disloc_state,
        )
        self._disloc_state = disloc_res.state

        # Stage 3: Grain boundary & triple junction topology
        surf_indices = np.flatnonzero(
            (tracked_atom_gids > 0)
            & (seg.gb_fraction > self._cfg.boundary.surface_gb_fraction)
        )
        if surf_indices.size > 0:
            gb_finder = CutoffNeighborFinder(self._cfg.boundary.gb_cutoff, data)
            gb_pairs = gb_finder.find_all(indices=surf_indices)[0]
        else:
            gb_pairs = np.empty((0, 2), dtype=np.intp)

        topo = self._boundary.analyze(
            atom_grain_ids=tracked_atom_gids,
            gb_fractions=seg.gb_fraction,
            surface_neighbor_pairs=gb_pairs,
            max_original_grain_id=self._max_original_grain_id,
            tracked_gb_signatures=None if is_first else self._gb_signatures,
            tracked_tj_signatures=None if is_first else self._tj_signatures,
        )
        if is_first:
            self._gb_signatures = topo.gb_signatures
            self._tj_signatures = topo.tj_signatures

        # Attach particle properties to OVITO data
        data.particles_.create_property("cluster", data=seg.cluster_ids)
        data.particles_.create_property("group", data=disloc_res.group_ids)
        data.particles_.create_property("totgroup", data=disloc_res.cumulative_counts)
        data.particles_.create_property("gban", data=topo.gban)

        if self._cfg.marker.enabled:
            flags, self._marker_ids = self._markers.compute(
                pids, positions, self._marker_ids
            )
            for name, arr in flags.items():
                data.particles_.create_property(name, data=arr)

        # Optional legacy text reports
        if self._text_writer is not None:
            self._write_legacy_reports(
                step=step,
                is_first=is_first,
                pids=pids,
                positions=positions,
                box_center=seg.box_center,
                box=box,
                tracked_grains=tracked_grains,
                disloc_res=disloc_res,
                topo=topo,
            )

        return StepSummary(
            step=step,
            n_atoms=pids.shape[0],
            n_grains=len(tracked_grains),
            n_dislocation_clusters=len(disloc_res.clusters),
            n_grain_boundaries=int(topo.gb_signatures.shape[0]),
            n_triple_junctions=int(topo.tj_signatures.shape[0]),
        )

    def _track_grains(
        self,
        local_cluster_ids: np.ndarray,
        local_grains: list[GrainRecord],
        is_first: bool,
        box: SimulationBox,
    ) -> tuple[np.ndarray, list[GrainRecord]]:
        if not local_grains:
            if self._grain_history is None:
                self._grain_history = GrainHistory(
                    np.empty(0, dtype=np.int64),
                    np.empty((0, 3), dtype=np.float64),
                    np.empty(0, dtype=np.int64),
                )
            return np.full(local_cluster_ids.shape[0], -1, dtype=np.int64), []

        centers = np.vstack([g.center for g in local_grains])
        counts = np.array([g.atom_count for g in local_grains], dtype=np.int64)
        assigned_ids, updated_history = self._tracker.match(
            centers, counts, None if is_first else self._grain_history, box
        )
        self._grain_history = updated_history

        tracked_atom_gids = np.full(local_cluster_ids.shape[0], -1, dtype=np.int64)
        max_local = max(g.grain_id for g in local_grains)
        remap = np.full(max_local + 1, -1, dtype=np.int64)
        for g, new_id in zip(local_grains, assigned_ids):
            remap[g.grain_id] = int(new_id)
        in_grain = local_cluster_ids >= 0
        tracked_atom_gids[in_grain] = remap[local_cluster_ids[in_grain]]

        if is_first:
            self._max_original_grain_id = int(tracked_atom_gids.max())

        tracked_records = [
            GrainRecord(int(gid), g.center, g.atom_count)
            for gid, g in zip(assigned_ids, local_grains)
        ]
        return tracked_atom_gids, tracked_records

    def _write_legacy_reports(
        self,
        step: int,
        is_first: bool,
        pids: np.ndarray,
        positions: np.ndarray,
        box_center: np.ndarray,
        box: SimulationBox,
        tracked_grains: list[GrainRecord],
        disloc_res: DislocationResult,
        topo: BoundaryTopologyResult,
    ) -> None:
        assert self._text_writer is not None
        assert self._grain_history is not None

        self._text_writer.write_grains(
            step=step,
            is_first_step=is_first,
            grains=tracked_grains,
            box_center=box_center,
            history=self._grain_history,
            max_original_grain_id=self._max_original_grain_id,
        )
        self._text_writer.write_dislocation_arrays(
            particle_ids=pids,
            cumulative_counts=disloc_res.cumulative_counts,
        )
        if is_first:
            self._text_writer.write_signatures(
                topo.gb_signatures, topo.tj_signatures
            )
        self._text_writer.write_periodic_features(
            step=step,
            positions=positions,
            box_center=box_center,
            box=box,
            history=self._grain_history,
            max_original_grain_id=self._max_original_grain_id,
            topology=topo,
            dislocation_clusters=disloc_res.clusters,
        )

    def _save_checkpoint(self) -> None:
        if self._grain_history is None or self._disloc_state is None:
            return
        self._store.save(
            CheckpointState(
                grain_history=self._grain_history,
                max_original_grain_id=self._max_original_grain_id,
                dislocation_state=self._disloc_state,
                gb_signatures=(
                    self._gb_signatures
                    if self._gb_signatures is not None
                    else np.empty((0, 0), dtype=np.int16)
                ),
                tj_signatures=(
                    self._tj_signatures
                    if self._tj_signatures is not None
                    else np.empty((0, 0), dtype=np.int16)
                ),
                marker_ids=self._marker_ids,
            )
        )

    def _load_checkpoint(self) -> None:
        state = self._store.load()
        self._grain_history = state.grain_history
        self._max_original_grain_id = state.max_original_grain_id
        self._disloc_state = state.dislocation_state
        self._gb_signatures = state.gb_signatures
        self._tj_signatures = state.tj_signatures
        self._marker_ids = state.marker_ids


def run_analysis(config: AnalysisConfig) -> list[StepSummary]:
    """Convenience entry point to execute the grain analysis pipeline."""
    return GrainAnalysisPipeline(config).run()
