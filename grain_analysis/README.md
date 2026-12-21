# `grain_analysis`

A modular, high-performance Python package for analyzing polycrystalline LAMMPS atomic dump trajectories (powered by NumPy and OVITO). It is a clean, generic, SOLID rewrite of `shapesi_e.py` with no hardcoded atom counts or global state.

---

## What `grain_analysis` Does

For each dump step in a trajectory, the pipeline runs up to four stages:

1. **Grain Segmentation & Cross-Step Tracking (`grains.py`)**
   - Classifies atoms as bulk vs. grain-boundary (GB) using a coordination/structure property (default `c_cnt > 3.0`).
   - Computes each atom's local GB neighbor fraction (`avcnt`) within a cutoff radius (`neighbor_cutoff`, default `3.0`).
   - Splits non-GB atoms into **core** (`avcnt < 0.2`) and **shell** (`0.2 <= avcnt < 0.6`), finds connected core components with vectorized Shiloach-Vishkin connected components (`graph.py`), and attaches adjacent shell atoms.
   - Filters out small fragments (`<= min_atoms`, default `1000`), computes periodic centers of mass, and matches grains across steps by periodic distance (`max_shift`) and relative atom-count tolerance (`size_tolerance`) to preserve grain IDs over time.

2. **Dislocation Clustering & Cumulative Tracking (`dislocations.py`)**
   - Uses atomic displacements (computed by OVITO's `CalculateDisplacementsModifier`) to filter displaced atoms (`|d| > min_displacement`, default `0.7`).
   - Clusters spatially adjacent displaced atoms whose displacement vectors align (`|dir_i · dir_j| > direction_alignment`, default `0.9`) and whose displacement magnitude stays within `max_delta_displacement` of the cluster mean.
   - Reuses the neighbor graph from Stage 1 when cutoffs match and tracks cumulative dislocation counts per atom across steps in $O(N \log N)$ time using particle-ID alignment.
   - Computes per-cluster metrics: atom count, center, periodic max length, endpoints, mean/max displacement, direction, and mean `c_cnt`.

3. **Grain Boundary & Triple Junction Topology (`boundaries.py`)**
   - Finds GB atoms (`grain_id == -1`) within `gb_cutoff` (default `10.0`) of grain surface atoms (`avcnt > surface_gb_fraction`).
   - Builds grain-incidence tables to count how many distinct grains touch each GB atom (`gban`):
     - `gban == 2`: normal grain boundary (GB)
     - `gban == 3`: triple junction (TJ)
     - `gban > 3`: higher-order junction
   - Extracts unique GB and TJ grain-combination signatures on the first step and tracks them across subsequent steps, optionally exporting atom coordinates at configurable step intervals (`tj_interval`, `gb_interval`, `shape_interval`).

4. **Optional Fiducial Grid Markers (`markers.py`)**
   - When enabled, tags atoms lying in periodic spatial bands (`|pos_axis| % spacing < band_width`) on the first step and tracks those particle IDs across later steps as `bx`, `by`, and `bz`.

---

## Package Structure

| Module                   | Responsibility                                                                                                                |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------- |
| `config.py`              | Immutable configuration dataclasses (`AnalysisConfig`, `GrainConfig`, `DislocationConfig`, `BoundaryConfig`, `MarkerConfig`). |
| `geometry.py`            | Periodic simulation box (`SimulationBox`), minimum-image distances, safe periodic center of mass, periodic max diameter.      |
| `graph.py`               | Vectorized NumPy Shiloach-Vishkin connected components.                                                                       |
| `grains.py`              | `GrainSegmenter`, `GrainTracker`, `GrainRecord`, `GrainHistory`.                                                              |
| `dislocations.py`        | `DislocationAnalyzer`, `DislocationCluster`, `DislocationState`.                                                              |
| `boundaries.py`          | `BoundaryTopologyAnalyzer`, `BoundaryTopologyResult`, `group_rows_by_signature`.                                              |
| `markers.py`             | `FiducialMarkerAnalyzer` for optional `bx`/`by`/`bz` markers.                                                                 |
| `io_store.py`            | Fast binary `.npz` checkpointing (`StateStore`) and buffered legacy text export (`LegacyTextWriter`).                         |
| `pipeline.py`            | OVITO-backed coordinator (`GrainAnalysisPipeline`, `run_analysis`, `StepSummary`).                                            |
| `cli.py` / `__main__.py` | Command-line interface (`python -m grain_analysis`).                                                                          |

---

## How to Use `grain_analysis` in Other Code

Ensure the parent directory containing `grain_analysis/` is on `PYTHONPATH` (or run from the repository root).

### 1. Run the Full Pipeline from Another Python Script

Use `AnalysisConfig` and `run_analysis()` when you want to drive the entire OVITO pipeline programmatically from a batch script, notebook, or workflow:

```python
from pathlib import Path
from grain_analysis import (
    AnalysisConfig,
    BoundaryConfig,
    DislocationConfig,
    GrainConfig,
    MarkerConfig,
    run_analysis,
)

config = AnalysisConfig(
    input_pattern="data/stp.dmp.{step}",
    output_dir=Path("results/run_01"),
    start_step=1,
    end_step=20,
    resume=False,              # Set True to continue from checkpoint_state.npz
    export_dump=True,          # Write outputfile.<step>.dump
    legacy_text_outputs=True,  # Write clusters, tot_dislocation, etc.
    save_checkpoint=True,      # Save checkpoint_state.npz after each step
    cnt_property="c_cnt",      # Custom coordination property name if needed
    grain=GrainConfig(
        neighbor_cutoff=3.0,
        bulk_cnt_max=3.0,
        min_atoms=1000,
        max_shift=6.0,
        size_tolerance=0.2,
    ),
    dislocation=DislocationConfig(
        min_displacement=0.7,
        neighbor_cutoff=3.0,
        direction_alignment=0.9,
        min_atoms=4,
    ),
    boundary=BoundaryConfig(
        gb_cutoff=10.0,
        tj_interval=10,
        gb_interval=20,
        shape_interval=60,
    ),
    marker=MarkerConfig(enabled=False),
)

summaries = run_analysis(config)
for s in summaries:
    print(
        f"Step {s.step}: {s.n_grains} grains, "
        f"{s.n_dislocation_clusters} dislocations, "
        f"{s.n_grain_boundaries} GBs, {s.n_triple_junctions} TJs"
    )
```

### 2. Reuse Individual Analyzers on Your Own NumPy Arrays (No OVITO Required)

Every core analyzer is decoupled from OVITO and file I/O. You can import and call them directly in custom analysis scripts, post-processors, or ML pipelines:

```python
import numpy as np
from grain_analysis.config import GrainConfig, DislocationConfig, BoundaryConfig
from grain_analysis.geometry import SimulationBox, periodic_distances
from grain_analysis.grains import GrainSegmenter, GrainTracker
from grain_analysis.dislocations import DislocationAnalyzer
from grain_analysis.boundaries import BoundaryTopologyAnalyzer

box = SimulationBox(lx=200.0, ly=200.0, lz=200.0)

# 1) Segment grains from your own positions, c_cnt, and neighbor pairs (shape: (E, 2))
segmenter = GrainSegmenter(GrainConfig(min_atoms=500))
seg = segmenter.segment(positions, c_cnt, neighbor_pairs, box)
# seg.cluster_ids  -> int64 array (-1 for GB, >= 2 for grains)
# seg.gb_fraction  -> float64 array of local GB neighbor fraction
# seg.grains       -> list[GrainRecord(grain_id, center, atom_count)]

# 2) Track grains across frames
tracker = GrainTracker(GrainConfig(max_shift=6.0, size_tolerance=0.2))
centers = np.vstack([g.center for g in seg.grains])
counts = np.array([g.atom_count for g in seg.grains], dtype=np.int64)
assigned_ids, history = tracker.match(centers, counts, history=None, box=box)

# 3) Detect dislocation clusters
disloc = DislocationAnalyzer(DislocationConfig(min_displacement=0.7))
disloc_res = disloc.analyze(
    particle_ids=pids,
    positions=positions,
    displacements=displacements,
    c_cnt=c_cnt,
    neighbor_pairs=neighbor_pairs,
    box=box,
    state=None,  # Pass disloc_res.state into the next frame
)

# 4) Analyze GB & triple-junction topology
topo_analyzer = BoundaryTopologyAnalyzer(BoundaryConfig())
topo = topo_analyzer.analyze(
    atom_grain_ids=seg.cluster_ids,
    gb_fractions=seg.gb_fraction,
    surface_neighbor_pairs=surface_pairs,
    max_original_grain_id=int(seg.cluster_ids.max()),
    tracked_gb_signatures=None,
    tracked_tj_signatures=None,
)
# topo.gban -> number of adjacent grains per atom (0 for bulk, 2 for GB, 3 for TJ)
```

### 3. Load Saved Checkpoints in Downstream Scripts

After a run finishes, other scripts can load `checkpoint_state.npz` directly via `StateStore`:

```python
from pathlib import Path
from grain_analysis.io_store import StateStore

state = StateStore(Path("results/run_01")).load()
print("Tracked grain IDs:", state.grain_history.grain_ids)
print("Grain centers:\n", state.grain_history.centers)
print("GB signatures:", state.gb_signatures.shape)
print("TJ signatures:", state.tj_signatures.shape)
```

### 4. Use from the Command Line

```powershell
# Basic single-step run
.\.venv\Scripts\python.exe -m grain_analysis --input "stp.dmp.{step}" --start 1 --end 1 --output-dir out

# Multi-step run with custom thresholds
.\.venv\Scripts\python.exe -m grain_analysis --input "stp.dmp.{step}" --start 1 --end 50 --output-dir out --min-grain-atoms 500 --gb-cutoff 12.0

# Resume an interrupted run from out/checkpoint_state.npz
.\.venv\Scripts\python.exe -m grain_analysis --input "stp.dmp.{step}" --start 51 --end 100 --output-dir out --resume

# Fast mode: skip legacy text files and dump export (only compute & save .npz checkpoint)
.\.venv\Scripts\python.exe -m grain_analysis --input "stp.dmp.{step}" --start 1 --end 50 --output-dir out --no-legacy-text --no-export-dump

# Enable fiducial markers (bx, by, bz)
.\.venv\Scripts\python.exe -m grain_analysis --input "stp.dmp.{step}" --start 1 --end 10 --output-dir out --enable-markers
```

Run `python -m grain_analysis --help` to see all available CLI flags.

---

## Outputs Reference

### Exported LAMMPS Dump (`outputfile.<step>.dump`)

Contains columns:
`Particle Identifier`, `Particle Type`, `Position.X`, `Position.Y`, `Position.Z`, `c_cnt` (or configured `--cnt-property`), `cluster`, `gban`, `group`, `totgroup` (plus `bx`, `by`, `bz` when `--enable-markers` is set).

- `cluster`: Frame-local grain ID (`-1` for GB/unassigned, `>= 2` for grains).
- `gban`: Number of distinct adjacent grains for GB atoms (`0` for bulk, `2` for GB, `3` for TJ).
- `group`: Dislocation cluster ID for the current frame (`-10` if below displacement threshold, `0` if cluster too small, `>= 1` for valid dislocation clusters).
- `totgroup`: Cumulative count of steps in which the atom belonged to a valid dislocation cluster.

### Checkpoint & Text Files (in `output_dir`)

- `checkpoint_state.npz`: Binary NumPy archive storing grain history, dislocation state, GB/TJ signatures, and marker IDs for instant $O(N)$ resume.
- `clusters`: Per-step grain summary (`step grain_id dx dy dz atom_count`, centered relative to box CoM).
- `rewrithgrains` / `rewmaxnumofgraininhist`: Tracked grain history and max initial grain ID.
- `ind_grain_boundary_list` / `ind_triple_junc_list`: Unique GB and TJ incidence signatures from the first step.
- `tot_dislocation` / `tot_id`: Per-atom cumulative dislocation counts and particle IDs.
- `tj_location<k>`, `gb_location<k>`, `atom_location<k>`: Periodic coordinate dumps of TJs, GBs, and grain-boundary shells.
- `dislocation_atoms`: Per-step summary of detected dislocation clusters and minimum distance to the nearest triple junction.

---

## Requirements & Tests

- Python 3.12+
- `numpy`
- `ovito` (required only for `pipeline.py` / CLI; core modules work with `numpy` alone)

Run the unit test suite:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s grain_analysis/tests -v
```
