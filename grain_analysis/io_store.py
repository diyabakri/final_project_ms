"""Fast checkpoint persistence (.npz) and buffered legacy text output writers."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from grain_analysis.boundaries import BoundaryTopologyResult, group_rows_by_signature
from grain_analysis.config import BoundaryConfig
from grain_analysis.dislocations import DislocationCluster, DislocationState
from grain_analysis.geometry import SimulationBox, periodic_distances
from grain_analysis.grains import GrainHistory, GrainRecord


@dataclass(slots=True)
class CheckpointState:
    """Complete cross-step state persisted between runs."""

    grain_history: GrainHistory
    max_original_grain_id: int
    dislocation_state: DislocationState
    gb_signatures: np.ndarray
    tj_signatures: np.ndarray
    marker_ids: dict[str, np.ndarray]


class StateStore:
    """Saves and loads cross-step pipeline state in fast binary .npz format."""

    FILENAME = "checkpoint_state.npz"

    def __init__(self, output_dir: Path) -> None:
        self._path = Path(output_dir) / self.FILENAME

    def exists(self) -> bool:
        return self._path.exists()

    def save(self, state: CheckpointState) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "grain_ids": state.grain_history.grain_ids,
            "grain_centers": state.grain_history.centers,
            "grain_counts": state.grain_history.atom_counts,
            "max_original_grain_id": np.array([state.max_original_grain_id], dtype=np.int64),
            "disloc_pids": state.dislocation_state.particle_ids,
            "disloc_counts": state.dislocation_state.cumulative_counts,
            "gb_signatures": state.gb_signatures,
            "tj_signatures": state.tj_signatures,
        }
        for key, arr in state.marker_ids.items():
            payload[f"marker_{key}"] = arr
        np.savez(self._path, **payload)

    def load(self) -> CheckpointState:
        with np.load(self._path) as data:
            marker_ids = {
                k.removeprefix("marker_"): data[k].copy()
                for k in data.files
                if k.startswith("marker_")
            }
            return CheckpointState(
                grain_history=GrainHistory(
                    grain_ids=data["grain_ids"].copy(),
                    centers=data["grain_centers"].copy(),
                    atom_counts=data["grain_counts"].copy(),
                ),
                max_original_grain_id=int(data["max_original_grain_id"][0]),
                dislocation_state=DislocationState(
                    particle_ids=data["disloc_pids"].copy(),
                    cumulative_counts=data["disloc_counts"].copy(),
                ),
                gb_signatures=data["gb_signatures"].copy(),
                tj_signatures=data["tj_signatures"].copy(),
                marker_ids=marker_ids,
            )


class LegacyTextWriter:
    """Writes buffered legacy-compatible text reports without per-atom Python I/O."""

    def __init__(self, output_dir: Path, boundary_cfg: BoundaryConfig) -> None:
        self._dir = Path(output_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._bcfg = boundary_cfg

    def write_grains(
        self,
        step: int,
        is_first_step: bool,
        grains: list[GrainRecord],
        box_center: np.ndarray,
        history: GrainHistory,
        max_original_grain_id: int,
    ) -> None:
        mode = "w" if is_first_step else "a"
        lines = [
            f"{step} {g.grain_id} {float(g.center[0] - box_center[0])!r} "
            f"{float(g.center[1] - box_center[1])!r} {float(g.center[2] - box_center[2])!r} "
            f"{g.atom_count} \n"
            for g in grains
        ]
        with (self._dir / "clusters").open(mode, encoding="utf-8") as f:
            f.writelines(lines)

        hist_lines = [
            f"{int(cnt)} {int(gid)} {float(c[0])!r} {float(c[1])!r} {float(c[2])!r}\n"
            for cnt, gid, c in zip(
                history.atom_counts, history.grain_ids, history.centers
            )
        ]
        with (self._dir / "rewrithgrains").open("w", encoding="utf-8") as f:
            f.writelines(hist_lines)

        if is_first_step:
            (self._dir / "rewmaxnumofgraininhist").write_text(
                repr(int(max_original_grain_id)), encoding="utf-8"
            )

    def write_dislocation_arrays(
        self,
        particle_ids: np.ndarray,
        cumulative_counts: np.ndarray,
    ) -> None:
        disloc_text = "\n".join(map(str, cumulative_counts.astype(np.float64).tolist())) + "\n"
        (self._dir / "tot_dislocation").write_text(disloc_text, encoding="utf-8")

        pid_text = "\n".join(map(str, particle_ids.astype(np.int64).tolist())) + "\n"
        (self._dir / "tot_id").write_text(pid_text, encoding="utf-8")

    def write_signatures(
        self,
        gb_signatures: np.ndarray,
        tj_signatures: np.ndarray,
    ) -> None:
        self._write_signature_file("ind_grain_boundary_list", gb_signatures)
        self._write_signature_file("ind_triple_junc_list", tj_signatures)

    def _write_signature_file(self, filename: str, signatures: np.ndarray) -> None:
        if signatures.shape[0] == 0:
            (self._dir / filename).write_text("", encoding="utf-8")
            return
        n_cols = signatures.shape[1]
        lines = [
            f"{n_cols} " + " ".join(repr(float(v)) for v in row) + " \n"
            for row in signatures
        ]
        with (self._dir / filename).open("w", encoding="utf-8") as f:
            f.writelines(lines)

    def write_periodic_features(
        self,
        step: int,
        positions: np.ndarray,
        box_center: np.ndarray,
        box: SimulationBox,
        history: GrainHistory,
        max_original_grain_id: int,
        topology: BoundaryTopologyResult,
        dislocation_clusters: list[DislocationCluster],
    ) -> None:
        gb_pos = positions[topology.gb_atom_indices]

        if step % self._bcfg.tj_interval == 0:
            self._write_grouped_locations(
                prefix="tj_location",
                step=step,
                box_center=box_center,
                box=box,
                gb_pos=gb_pos,
                groups=group_rows_by_signature(
                    topology.orig_incidence, topology.tj_signatures
                ),
            )

        if step % self._bcfg.gb_interval == 0:
            self._write_grouped_locations(
                prefix="gb_location",
                step=step,
                box_center=box_center,
                box=box,
                gb_pos=gb_pos,
                groups=group_rows_by_signature(
                    topology.orig_incidence, topology.gb_signatures
                ),
            )

        if step % self._bcfg.shape_interval == 0:
            self._write_grain_shapes(
                step=step,
                box_center=box_center,
                box=box,
                history=history,
                max_original_grain_id=max_original_grain_id,
                gb_pos=gb_pos,
                orig_incidence=topology.orig_incidence,
            )

        if dislocation_clusters:
            self._write_dislocation_summary(
                step=step,
                box=box,
                tj_positions=gb_pos[topology.triple_junction_mask],
                clusters=dislocation_clusters,
            )

    def _write_grouped_locations(
        self,
        prefix: str,
        step: int,
        box_center: np.ndarray,
        box: SimulationBox,
        gb_pos: np.ndarray,
        groups: dict[int, np.ndarray],
    ) -> None:
        header = (
            f"round:  {step} {float(box_center[0])!r} {float(box_center[1])!r} {float(box_center[2])!r} "
            f"{float(box.lx)!r} {float(box.ly)!r} {float(box.lz)!r}\n"
        )
        for sig_idx, rows in groups.items():
            if rows.size <= self._bcfg.min_feature_atoms:
                continue
            coords = gb_pos[rows]
            with (self._dir / f"{prefix}{sig_idx}").open("a", encoding="utf-8") as f:
                f.write(header)
                np.savetxt(f, coords, fmt="%.17g")

    def _write_grain_shapes(
        self,
        step: int,
        box_center: np.ndarray,
        box: SimulationBox,
        history: GrainHistory,
        max_original_grain_id: int,
        gb_pos: np.ndarray,
        orig_incidence: np.ndarray,
    ) -> None:
        centers_by_id = {
            int(gid): center
            for gid, center in zip(history.grain_ids, history.centers)
        }
        n_grain_cols = max(0, orig_incidence.shape[1] - 1)
        for col in range(n_grain_cols):
            rows = np.flatnonzero(orig_incidence[:, col] > 0)
            if rows.size <= self._bcfg.min_feature_atoms:
                continue
            gid = col + 2
            gcenter = centers_by_id.get(gid, np.zeros(3))
            header = (
                f"round:  {step} {float(box_center[0])!r} {float(box_center[1])!r} {float(box_center[2])!r} "
                f"{float(gcenter[0])!r} {float(gcenter[1])!r} {float(gcenter[2])!r} "
                f"{float(box.lx)!r} {float(box.ly)!r} {float(box.lz)!r}\n"
            )
            with (self._dir / f"atom_location{col}").open("a", encoding="utf-8") as f:
                f.write(header)
                np.savetxt(f, gb_pos[rows], fmt="%.17g")

    def _write_dislocation_summary(
        self,
        step: int,
        box: SimulationBox,
        tj_positions: np.ndarray,
        clusters: list[DislocationCluster],
    ) -> None:
        lines = [f"round:   {step}\n"]
        for c in clusters:
            if tj_positions.shape[0] > 0:
                min_tj_dist = float(periodic_distances(tj_positions, c.center, box).min())
            else:
                min_tj_dist = float("inf")
            span = c.endpoint_top - c.endpoint_bottom
            lines.append(
                f"{c.atom_count} {float(c.center[0])!r} {float(c.center[1])!r} {float(c.center[2])!r} "
                f"{float(c.length)!r} {float(c.mean_cnt)!r} {float(c.max_displacement)!r} "
                f"{float(c.max_direction[0])!r} {float(c.max_direction[1])!r} {float(c.max_direction[2])!r} "
                f"{float(span[0])!r} {float(span[1])!r} {float(span[2])!r} {float(min_tj_dist)!r} "
                f"{float(c.mean_displacement)!r}\n"
            )
        with (self._dir / "dislocation_atoms").open("a", encoding="utf-8") as f:
            f.writelines(lines)
