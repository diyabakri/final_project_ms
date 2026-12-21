# `intersections` — Optimized MD Analysis & Defect Insertion Toolkit

`intersections` is a vectorized, SOLID-refactored Python reimplementation of the `mdanlz` molecular dynamics (MD) analysis and LAMMPS dump modification toolkit. It replaces pure-Python nested loops with NumPy/SciPy/LAPACK operations, replaces the custom Lehmer RNG with NumPy's `np.random.Generator` (PCG64), and fixes the periodic boundary condition (PBC) sign bug from the earlier Python port.

---

## What It Does

- **LAMMPS Dump I/O**: Bulk-reads LAMMPS trajectory frames (orthorhombic and triclinic/tilted boxes, positions, atom types, velocities, `c_cnt`, `c_cna`, `mol`) and writes LAMMPS data/dump files.
- **Spatial Neighbor Search**: Builds nearest-neighbor lists using C++ periodic `scipy.spatial.cKDTree` (multi-threaded) for orthorhombic boxes and a vectorized cell-list fallback for triclinic boxes.
- **Defect & Cluster Insertion**:
  - `addiv`: Inserts split-interstitial/vacancy pairs at high-CNT sites using vectorized inverse-distance energy minimization (`amir_f.minimal_distances`).
  - `addc`: Inserts type-2 (e.g. carbon) atomic clusters at bulk or grain-boundary sites.
- **Microstructure & Dynamics Analysis**:
  - **Local structure**: Averaged CNA (`comp_avgcna`), averaged CNT and variance (`comp_avgcnt`), local species concentration (`comp_ptype`), Steinhardt bond-orientational order parameters $q_l, w_l$ (`comp_ql`).
  - **Clusters & grains**: Iterative BFS cluster/grain identification, center of mass, radius of gyration, and batched inertia-tensor eigensolve (`cluster`).
  - **Displacements & diffusion**: Per-atom and CM-corrected displacements (`comp_dr`), neighbor-relative displacements (`comp_drn`), heterogeneous radial displacement histograms (`comp_hrdr`), concentric-shell mixing profiles (`comp_mix_prof`), radial histograms (`comp_hdr`).
- **Math Utilities**: Vectorized 3-D geometry (`v3d`), LAPACK 3×3 symmetric eigensolver (`eigen3x3`), SciPy spherical harmonics (`spherical_harmonics`), memoized Wigner 3-J/6-J/9-J and Clebsch-Gordan symbols (`wigner`), C-speed lock-step sorting (`quicksort`).

---

## Key Improvements Over `src_python`

1. **No Lehmer RNG**: `lehmer_rng.py` is removed. `addc`, `addiv`, and `comp_hrdr` accept an optional `np.random.Generator` for reproducibility and modern statistical quality.
2. **Performance**: ~60× faster on a 1,000-atom benchmark; builds cell index + neighbor list for 634,758 atoms (`stp.dmp.1`) in ~1.2 seconds.
3. **PBC Sign Bug Fix**: `frame.v_minus` now wraps negative and positive minimum-image displacements symmetrically (`np.copysign(box, dx)`), matching `src/frame.f90`.
4. **No Recursion Overflow**: `cluster.comp_cluster` uses iterative BFS instead of recursion.
5. **Clean Package Imports**: All modules use package-relative imports so `intersections` can be imported cleanly from any working directory.

---

## Requirements

- Python 3.10+
- `numpy`
- `scipy`

---

## CLI Usage

Run from the repository root:

```bash
python -m intersections.mod_dump stp.dmp.1 rcell 4.0 power 6.0 addi 2 0.9 addv 2
```

Supported flags for `mod_dump`:

- `rcell <float>`: Neighbor cutoff radius (required, in Å).
- `addi <n> <r>`: Number of interstitials and spacing parameter.
- `addv <n>`: Number of vacancies.
- `power <float>`: Exponent for inverse-distance interstitial optimization.
- `cnt_max <float>`: Minimum CNT threshold (default `4.0`).
- `pbc <x> <y> <z>`: Periodic flags (`1` or `0` per axis, default `1 1 1`).
- `z`: Restrict defect placement to `53 <= |z| <= 63`.
- `v`: Disable velocity reading/zeroing.
- `d` / `dmp`: Enable debug / dump output.

---

## Using `intersections` in Other Python Code

Make sure the parent directory of `intersections` is on `sys.path` (or `PYTHONPATH`), then import modules directly.

### 1. Read a LAMMPS Dump & Query Neighbors

```python
from intersections import frame as fr
from intersections import frame_com as fc
from intersections import neighbors as nei
from intersections.read_dump_lmps import read_dump_file

# Enable optional columns before reading
fc.kread_cnt = True
fr.kread_vel = True

with open("stp.dmp.1", "r", encoding="utf-8") as fp:
    while not read_dump_file(fp):
        nei.rcell = 4.0
        nei.fill_cells()
        nei.fill_neilist()

        # Query 12 nearest neighbors of atom 0
        n_found, nbr_ids, nbr_dists = nei.get_nneis_p(0, 12)
        print(f"Frame {fr.iframetime}: {fr.natoms} atoms, atom 0 has {n_found} neighbors")
```

### 2. Run Analysis Modules (Avg-CNT, Steinhardt $q_l/w_l$, Clusters)

```python
from intersections import frame as fr
from intersections import frame_com as fc
from intersections import comp_avgcnt, comp_ql, comp_ql_com as cqc
from intersections import cluster, cluster_com as ccm

# Averaged CNT
fc.kavrg_cnt = True
fc.rc_avgcnt = 4.0
fc.nreq_acnt = 12
fc.alloc_frame_com(fr.natoms)
comp_avgcnt.calc_avgcnt()
# Results in fc.a_cnt and fc.a_cntv

# Steinhardt q4 and w4
cqc.kcalc_ql = True
cqc.kcalc_wl = True
cqc.ql_req = 4
cqc.wl_req = 4
cqc.nreq_ql = 12
comp_ql.pre_calc_ql(1)
comp_ql.get_ql()
# Results in cqc.ql[:, 3] and cqc.wl[:, 3]

# Cluster identification by grain CNT threshold
fc.k_clstr = True
fc.mode_clstr.mode = ccm.grain_mode_cnt
fc.mode_clstr.rc = 4.0
fc.mode_clstr.bound_val = 5.0
fc.mode_clstr.cond_lt = True
fc.alloc_frame_com(fr.natoms)
cluster.comp_cluster()
csize, cval = cluster.prnt_clstr()
```

### 3. Insert Defects with a Deterministic RNG

```python
import numpy as np
from intersections import addiv, addc, global_ as glb

rng = np.random.default_rng(42)

# Interstitial + vacancy pairs (writes addiv.dat)
glb.power = 6.0
addiv.naddi = 2
addiv.naddv = 2
addiv.cnt_max = 4.0
addiv.do_addiv(rng=rng)

# Type-2 clusters (writes addc.dat)
addc.naddc = 2
addc.ninc = 5
addc.cnt_max = 4.0
addc.key_gb = True
addc.do_addc(rng=rng)
```

### 4. Use Standalone Math & Geometry Utilities

```python
import numpy as np
from intersections import v3d, eigen3x3, spherical_harmonics, wigner

# Batched Cartesian -> spherical-polar
vecs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
r, theta, phi = v3d.xyz2pol_batch(vecs)

# Batched 3x3 symmetric eigensolver (descending eigenvalues)
mats = np.array([np.diag([1.0, 3.0, 2.0]), np.eye(3)])
evals, evecs = eigen3x3.get_eigen3x3_batch(mats)

# Vectorized spherical harmonics & memoized Wigner 3-J (doubled J/M args)
ylm = spherical_harmonics.y_lm_batch(4, 0, theta, phi)
w3j = wigner.THREEJ(2, 2, 0, 0, 0, 0)
```

---

## Module Reference

| Category               | Modules                                                                                                                                                                                                                                                   |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Core & Config          | `global_.py`, `phys_const.py`, `int_str.py`, `memory.py`, `parse_line_ml.py`                                                                                                                                                                              |
| Math & Geometry        | `v3d.py`, `quicksort.py`, `mod_factorial.py`, `eigen3x3.py`, `spherical_harmonics.py`, `wigner.py`                                                                                                                                                        |
| Frame, I/O & Neighbors | `frame.py`, `frame_com.py`, `neighbors.py`, `read_dump_lmps.py`                                                                                                                                                                                           |
| Defect Insertion       | `amir_f.py`, `addiv.py`, `addc.py`                                                                                                                                                                                                                        |
| Analysis               | `cluster.py`, `cluster_com.py`, `comp_avgcna.py`, `comp_avgcnt.py`, `comp_ptype.py`, `comp_dr.py`, `comp_dr_com.py`, `comp_drn.py`, `comp_hdr.py`, `comp_hrdr.py`, `comp_mix_prof.py`, `comp_ql.py`, `comp_ql_com.py`, `comp_rotz.py`, `comp_rotz_com.py` |
| CLI & Entrypoint       | `control_subs.py`, `mod_dump_control_subs.py`, `mod_dumpc_control_subs.py`, `mod_dump.py`                                                                                                                                                                 |

> **Note on shared module state**: To preserve API compatibility with the original Fortran-style port, `frame`, `frame_com`, and `neighbors` hold active frame data at module level. If you process multiple independent frames concurrently in one process, run them in separate processes (e.g. `multiprocessing`) rather than threads.

---

## Running Tests

```bash
python -m unittest discover -s intersections/tests -v
```
