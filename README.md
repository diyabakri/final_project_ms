# Master's Final Project

<p align="center">
  <strong>Atomistic Polycrystal Simulation, Defect Insertion, HPC Relaxation &amp; Microstructure Analysis Pipeline</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/GUI-PyQt6-41CD52?style=flat-square&logo=qt&logoColor=white" alt="PyQt6" />
  <img src="https://img.shields.io/badge/MD-LAMMPS%20%2B%20Slurm-2563EB?style=flat-square" alt="LAMMPS + Slurm" />
  <img src="https://img.shields.io/badge/Analysis-OVITO%20%2B%20SciPy-0F766E?style=flat-square" alt="OVITO + SciPy" />
</p>

---

## Overview

This project provides a complete, end-to-end computational materials science workflow—accessible through both a **PyQt6 desktop GUI** and **headless Python CLIs**—for:

1. **Generating 3D periodic polycrystalline atomic structures** (Voronoi grains, BCC/FCC/SC lattices, overlap removal, and quadruple-junction detection).
2. **Inserting controlled point defects** (interstitials, vacancies, and solute clusters) with automatic OVITO visualization exports.
3. **Submitting and monitoring GPU/MPI LAMMPS relaxation jobs** on a remote **Slurm HPC cluster** over SSH/SFTP.
4. **Tracking microstructural evolution** (grain growth, dislocation clustering, grain boundaries, triple junctions, and fiducial markers) via **OVITO**.
5. **Detecting mobile dislocations** across paired simulation frames using an $O(N \log N)$ periodic `cKDTree` graph builder.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#ffffff', 'primaryColor': '#eef4ff', 'primaryTextColor': '#1e293b', 'primaryBorderColor': '#3b82f6', 'lineColor': '#475569', 'edgeLabelBackground': '#ffffff'}}}%%
flowchart LR
    S1["1. Polycrystal\n(allatoms.dat)"]:::stage
    S2["2. Intersections\n(addiv.dat + addiv_ovito.dump)"]:::stage
    HPC["5. HPC Cluster\n(SSH / SFTP / Slurm LAMMPS)"]:::hpc
    S3["3. Grain Analysis\n(OVITO + Checkpoints)"]:::stage
    S4["4. Mobile Dislocations\n(Periodic cKDTree)"]:::stage

    S1 --> S2
    S1 --> HPC
    S2 --> HPC
    HPC --> S3
    S2 --> S3
    S3 --> S4
    HPC --> S4

    classDef stage fill:#eef4ff,stroke:#3b82f6,color:#1e293b
    classDef hpc fill:#ecfdf5,stroke:#10b981,color:#065f46
```

---

## Table of Contents

- [Quick Start (From Zero)](#quick-start-from-zero)
- [Launching the Desktop GUI](#launching-the-desktop-gui)
- [Pipeline Stages (GUI & CLI)](#pipeline-stages-gui--cli)
  - [Stage 1 — Polycrystal Generator](#stage-1--polycrystal-generator)
  - [Stage 2 — Intersections & Defect Insertion](#stage-2--intersections--defect-insertion)
  - [Stage 3 — Grain & Microstructure Analysis](#stage-3--grain--microstructure-analysis)
  - [Stage 4 — Mobile Dislocation Detector](#stage-4--mobile-dislocation-detector)
  - [Stage 5 — HPC Cluster (SSH / SFTP / Slurm)](#stage-5--hpc-cluster-ssh--sftp--slurm)
- [Visualizing Outputs in OVITO](#visualizing-outputs-in-ovito)
- [Project Structure](#project-structure)
- [Running Tests](#running-tests)

---

## Quick Start (From Zero)

### 1. Prerequisites
- **Python 3.10+** (64-bit)
- **Git**
- *(Optional)* **OVITO Desktop** for interactive 3D visualization
- *(Optional)* SSH access to a **Slurm HPC cluster** with **LAMMPS** for Stage 5

### 2. Clone the Repository
```bash
git clone https://github.com/diyabakri/final_project_ms.git
cd final_project_ms
```

### 3. Create & Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install --upgrade pip
pip install numpy scipy PyQt6 paramiko ovito pytest
```

> **Note:** `ovito` is only required for **Stage 3 (Grain Analysis)**; Stages 1, 2, 4, and 5 run without it.

---

## Launching the Desktop GUI

Run the unified desktop application from the repository root:

```bash
python -m gui
```

### GUI Highlights
- **Keyboard Navigation**: Press `Ctrl+1` through `Ctrl+5` to switch stages, and `Esc` to dismiss status banners.
- **One-Click Stage Handoffs**: After a stage completes, click **Send Output to Stage N** to pass its output directly into the next stage.
- **Non-Blocking Execution**: All stages run on background worker threads (`QThreadPool` / `QThread`) with live log streaming and cancellation support.

---

## Pipeline Stages (GUI & CLI)

### Stage 1 — Polycrystal Generator

Generates a 3D periodic polycrystalline atomic structure using Voronoi tessellation, rotated crystal lattices (`SC`, `BCC`, or `FCC`), quadruple-junction detection, and periodic `cKDTree` overlap removal.

**CLI:**
```bash
python -m polycrystal
```

**Key Parameters (GUI Tab 1 / `PolycrystalConfig`):**
| Parameter | Default | Description |
| :--- | :---: | :--- |
| `a0` | `3.3` Å | Lattice constant |
| `d` | `80.0` Å | Target grain diameter |
| `nbase` | `2` | Crystal structure (`1` = SC, `2` = BCC, `4` = FCC) |
| `key_seed` | `2` | Seed strategy (`1` = Random, `2` = FCC + noise, `3` = BCC + noise) |
| `n_lat_grains` | `2` | Superlattice grain grid size |
| `seed` | `12345` | Deterministic RNG seed |

**Outputs (`output/polycrystal/`):**
- `allatoms.dat` — LAMMPS atomic input file (`atom_style atomic`)
- `allatoms_g.dat` — Grain-colored OVITO file (`type = 1..N` per grain)
- `percip.dat` — Quadruple-junction precipitate sites
- `dataseed.dat`, `neighbseed.dat`, `sizedistrib.dat`, `surface.dat`, `interface.dat` — Microstructure diagnostics

---

### Stage 2 — Intersections & Defect Insertion

Inserts controlled interstitial–vacancy Frenkel pairs (`mod_dump`) or type-2 solute/carbon clusters (`mod_dumpc`) into a LAMMPS dump file filtered by centrosymmetry (`c_cnt`).

**CLI:**
```bash
python -m intersections.mod_dump <input_dump> rcell 4.0 addi 2 0.9 addv 2 cnt_max 4.0
```

**Key Flags:**
| Flag | Description |
| :--- | :--- |
| `rcell <r>` | Spatial link-cell cutoff radius in Å (required) |
| `addi <n_i> <r_i>` | Insert `n_i` interstitials with radius `r_i` |
| `addv <n_v>` | Insert `n_v` paired vacancies |
| `cnt_max <val>` | Centrosymmetry threshold (default `4.0`) |
| `pbc <x> <y> <z>` | Periodic boundary toggles (`1` = on, `0` = off) |
| `v` | Disable velocity reading/writing |

**Outputs (`output/intersections/`):**
- `addiv.dat` — LAMMPS-ready data file (`atom_style atomic`, original matrix `type = 1` preserved)
- `addiv_ovito.dump` — OVITO visualization dump marking bulk (`type 1`, `is_inserted = 0`), interstitials (`type 2`, `is_inserted = 1`), and relocated vacancy-pair atoms (`type 3`, `is_inserted = 2`)

---

### Stage 3 — Grain & Microstructure Analysis

Runs a resumable, multi-step **OVITO** pipeline that segments and tracks grains across timesteps, clusters displaced-atom dislocations, classifies grain boundaries (`deg = 2`) vs. triple junctions (`deg >= 3`), and tracks optional periodic fiducial markers (`bx`, `by`, `bz`).

**CLI:**
```bash
python -m grain_analysis --input "stp.dmp.{step}" --start 1 --end 10 --output-dir output/grain_analysis
```

Add `--resume` to continue from an existing `checkpoint_state.npz`, or `--enable-markers` to track periodic spatial bands.

**Outputs (`output/grain_analysis/`):**
- `outputfile.{step}.dump` — Enriched LAMMPS dumps with grain IDs, dislocation IDs, cumulative counts, and `gban`
- `checkpoint_state.npz` — Resumable NumPy state archive
- Legacy text reports: `tot_dislocation`, `tot_id`, `ind_grain_boundary_list`, `ind_triple_junc_list`, `gb_location.*`, `tj_location.*`

---

### Stage 4 — Mobile Dislocation Detector

Compares paired initial/final LAMMPS dump frames (plain text or `.gz`) to isolate coherently gliding dislocation cores using minimum-image displacements and a periodic `cKDTree` neighbor graph.

**CLI (Single Pair):**
```bash
python -m mobile_dislocations \
  --initial-file stp.dmp.d.1.gz \
  --final-file stp.dmp.1.gz \
  --output-file stp.dmp.group.1
```

**CLI (Batch Folder Scan):**
```bash
# Processed pairs: stp.dmp.d.processed.* vs stp.dmp.processed.*
python -m mobile_dislocations path/to/dumps

# Raw gzipped pairs: stp.dmp.d.*.gz vs stp.dmp.*.gz
python -m mobile_dislocations path/to/dumps --scan-gz-raw
```

**Key Thresholds:** `--r-min 0.8`, `--r-max 5.0`, `--cutoff 3.0`, `--cos-theta-max 0.9`, `--min-atoms 6`.

**Outputs:**
- Annotated dump files with appended columns: `group dx dy dz displacement` (inactive atoms = `-10`)
- `moving_dislocations_count.txt` — Numerically sorted CSV of dislocation counts and cluster sizes per cycle

---

### Stage 5 — HPC Cluster (SSH / SFTP / Slurm)

Available in **GUI Tab 5 (`Ctrl+5`)** for running GPU/MPI **LAMMPS** relaxations (such as [in.re](in.re)) directly on a remote Linux Slurm cluster:

1. Enter your cluster **Host**, **Port**, **Username**, and **Password** or **SSH Keypair**, then click **Connect** (profiles save automatically to `~/.atom_pipeline_cluster.json`).
2. Use the built-in **SFTP Browser** to browse remote directories, upload `allatoms.dat` / `addiv.dat` / `in.re`, or download simulation outputs with live progress bars.
3. Configure Slurm resources (nodes, tasks, CPUs, GPUs, walltime, `srun`/`mpirun`/`direct` launcher), preview or edit the generated `.sbatch` script, and click **Submit Job**.
4. Monitor live `squeue` / `sacct` status, inspect `scontrol` details, tail `slurm-%j.out` and `log.lammps`, cancel jobs, and download outputs locally.

---

## Visualizing Outputs in OVITO

- **Isolating inserted defects (`addiv_ovito.dump`)**:
  1. Open `addiv_ovito.dump` in OVITO (inserted atoms appear in distinct colors immediately).
  2. In the **Modify** panel -> **Add modification...** -> **Expression selection**: enter `is_inserted == 0`.
  3. **Add modification...** -> **Delete selected** to hide bulk atoms and show only inserted defects.
- **Coloring grains on relaxed dumps**:
  - Open any relaxed dump -> **Polyhedral template matching (PTM)** (check *Output orientations*) -> **Grain segmentation**.

---

## Project Structure

```text
final_project_ms/
├── polycrystal/           # Stage 1: 3D Voronoi polycrystal generator
├── intersections/         # Stage 2: Interstitial/vacancy/cluster insertion + OVITO export
├── grain_analysis/        # Stage 3: Multi-step OVITO grain, GB/TJ & dislocation pipeline
├── mobile_dislocations/   # Stage 4: Periodic cKDTree mobile dislocation detector
├── gui/                   # PyQt6 desktop GUI + Stage 5 SSH/SFTP/Slurm cluster client
│   ├── ui/                # MainWindow, stage views, ClusterView, SftpBrowser
│   ├── cluster/           # ParamikoSSHClient, SlurmService, SftpService, workers
│   └── tests/             # GUI & cluster unit tests
├── in.re                  # Sample LAMMPS minimization + NPT relaxation script
└── README.md
```

---

## Running Tests

Run the full test suite from the repository root:

```bash
pytest
```

Or target individual packages:

```bash
pytest polycrystal/test_polycrystal.py
pytest intersections/test_addiv_ovito.py
pytest grain_analysis/tests/
pytest mobile_dislocations/tests/
pytest gui/tests/
```
