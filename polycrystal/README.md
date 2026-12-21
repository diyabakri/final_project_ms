# `polycrystal`

Headless, NumPy/SciPy-accelerated polycrystal generator refactored from `polycrystal_gen.py` into a modular, SOLID Python package with no UI dependencies.

## Requirements

- Python 3.10+
- `numpy`
- `scipy`

## Quick Start

### CLI

Run from the parent directory containing `polycrystal/`:

```bash
python -m polycrystal
```

This runs with default settings (`d=80.0`, BCC lattice seeds, `seed=12345`) and writes `allatoms.dat` and `percip.dat` to the current working directory.

### Python API

```python
from pathlib import Path
from polycrystal import PolycrystalConfig, PolycrystalGenerator

config = PolycrystalConfig(
    d=25.0,
    a0=3.3,
    nbase=2,          # 4=FCC, 2=BCC, 1=SC
    key_seed=3,       # 1=random, 2=FCC+noise, 3=BCC+noise
    seed=42,
    output_dir=Path("out"),
)

output_path = PolycrystalGenerator.from_config(config).run()
print(f"Wrote {output_path}")
```

## Configuration (`PolycrystalConfig`)

`PolycrystalConfig` is an immutable dataclass with the following fields:

| Field | Default | Description |
|-------|---------|-------------|
| `a0` | `3.3` | Matrix lattice parameter |
| `a02` | `3.3` | Alternate lattice parameter for grains in `ag_clstr` |
| `ab0` | `3.3` | Precipitate lattice parameter |
| `d` | `80.0` | Target grain diameter |
| `d_per` | `0.0` | Precipitate diameter (`0.0` = none) |
| `key_seed` | `3` | Seed placement mode: `1`=random, `2`=FCC+noise, `3`=BCC+noise |
| `n_lat_grains` | `2` | Lattice steps per axis for grain seeds |
| `mode_per_clr` | `2` | Quad-junction overlap clearing mode (`1`, `2`, or other=keep all) |
| `nbase` | `2` | Crystal basis atoms per unit cell: `4`=FCC, `2`=BCC, `1`=SC |
| `seed` | `12345` | Seed for `numpy.random.default_rng` |
| `ag_clstr` | `(15,)` | Grain indices assigned atom label `2` and lattice parameter `a02` |
| `output_dir` | `Path(".")` | Directory where output files are written |

## How It Works

`PolycrystalGenerator.run()` executes a 6-stage pipeline:

1. **Box & Cell Grid (`models.py`)**: `SimulationBox.from_config()` derives periodic box dimensions (`xl, yl, zl`) and builds a vectorized 27-neighbor link-cell table (`neicell`).
2. **Grain Seeding (`seeding.py`)**: A `SeedStrategy` generates `(nseed, 3)` grain center coordinates using `np.random.Generator`.
3. **Orientations & Neighbor Ordering (`grain_builder.py`)**: `generate_orientations()` samples Euler angles `(theta, phi, psi)` for grains `1..nseed-1`, and `sort_grain_distances()` orders neighbor grains by periodic squared distance.
4. **Vectorized Grain Construction (`grain_builder.py`)**: `GrainBuilder.build()` generates rotated lattice sites inside a sphere-bounded grid (`m = ceil(d0 / a_use) + 1`), wraps coordinates under periodic boundary conditions, prunes sites outside each grain's Voronoi skin in 16-neighbor chunks, and assigns atoms to link cells.
5. **Quad Junction Detection (`spatial.py`)**: `QuadJunctionLocator.locate()` finds link cells containing 4+ distinct non-zero grains and resolves neighboring junction overlaps according to `mode_per_clr`.
6. **Overlap Removal & Output (`spatial.py`, `writers.py`)**: `OverlapRemover.remove()` uses a periodic `scipy.spatial.cKDTree` to find pairs within `rcut` and marks overlapping atoms removed (`nlabel = 0`) in `(cell_id, atom_id)` order. Writers then persist `percip.dat` and `allatoms.dat`.

## Module Structure

| Module | Responsibility |
|--------|----------------|
| `models.py` | Immutable value objects and data containers (`PolycrystalConfig`, `SimulationBox`, `GrainSet`, `AtomCloud`, `QuadJunctions`) |
| `geometry.py` | Pure rotation matrix and crystal basis vector helpers |
| `seeding.py` | `SeedStrategy` protocol, `RandomSeedStrategy`, `LatticeSeedStrategy`, and factory |
| `grain_builder.py` | Orientation generation, neighbor distance sorting, and vectorized `GrainBuilder` |
| `spatial.py` | `QuadJunctionLocator` and `cKDTree`-backed `OverlapRemover` |
| `writers.py` | `AtomWriter` / `PrecipitateWriter` / `DiagnosticsWriter` protocols, `LammpsAtomWriter`, `PrecipitateDatWriter`, `FortranDiagnosticsWriter` |
| `generator.py` | Thin pipeline coordinator (`PolycrystalGenerator`) using dependency injection |
| `__main__.py` | CLI entrypoint (`python -m polycrystal`) |

## Using `polycrystal` in Other Code

Because `PolycrystalGenerator` depends on protocols (`SeedStrategy`, `AtomWriter`, `PrecipitateWriter`) and accepts `np.random.Generator`, you can integrate it without writing files to disk or modifying package code.

### Capture Atoms In-Memory (No Disk I/O)

```python
from pathlib import Path
import numpy as np
from polycrystal import AtomCloud, PolycrystalConfig, PolycrystalGenerator, QuadJunctions, SimulationBox


class MemoryAtomCapture:
    def __init__(self):
        self.coords = None
        self.labels = None

    def write(self, atoms: AtomCloud, box: SimulationBox, config: PolycrystalConfig, nseed: int, nper: int) -> Path:
        mask = atoms.nlabel != 0
        self.coords = np.column_stack((atoms.xd[mask], atoms.yd[mask], atoms.zd[mask]))
        self.labels = atoms.nlabel[mask]
        return Path("<memory>")


class NoOpPrecipWriter:
    def write(self, junctions: QuadJunctions, box: SimulationBox) -> Path:
        return Path("<memory>")


class NoOpDiagnosticsWriter:
    def write(self, grains, atoms: AtomCloud, box: SimulationBox) -> None:
        pass


capture = MemoryAtomCapture()
gen = PolycrystalGenerator.from_config(
    PolycrystalConfig(d=25.0, seed=7),
    atom_writer=capture,
    precip_writer=NoOpPrecipWriter(),
    diagnostics_writer=NoOpDiagnosticsWriter(),
)
gen.run()

print(capture.coords.shape)  # (N, 3) float32 surviving atom coordinates
```

### Plug In a Custom Seed Strategy

Implement the `SeedStrategy` protocol (`generate(box, rng) -> np.ndarray` of shape `(nseed, 3)` and dtype `float32`):

```python
import numpy as np
from polycrystal import PolycrystalConfig, PolycrystalGenerator, SimulationBox


class FixedSeeds:
    def generate(self, box: SimulationBox, rng: np.random.Generator) -> np.ndarray:
        return np.array([[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]], dtype=np.float32)


gen = PolycrystalGenerator.from_config(
    PolycrystalConfig(d=20.0),
    seed_strategy=FixedSeeds(),
)
gen.run()
```

### Use Individual Stages Directly

Each stage can be called standalone without `PolycrystalGenerator`:

```python
import numpy as np
from polycrystal.grain_builder import GrainBuilder, generate_orientations, sort_grain_distances
from polycrystal.models import GrainSet, PolycrystalConfig, SimulationBox
from polycrystal.seeding import create_seed_strategy
from polycrystal.spatial import OverlapRemover

cfg = PolycrystalConfig(d=20.0, seed=1)
box = SimulationBox.from_config(cfg)
rng = np.random.default_rng(cfg.seed)

xyz = create_seed_strategy(cfg).generate(box, rng)
theta, phi, psi = generate_orientations(len(xyz), rng)
grains = GrainSet(xyz=xyz, theta=theta, phi=phi, psi=psi, gindx=sort_grain_distances(xyz, box))

atoms = GrainBuilder(cfg).build(grains, box)
OverlapRemover(cfg).remove(atoms, box)
```

## Output Files

Matches all 8 files produced by `for/polyinon.f90`:

- **`allatoms.dat`**: LAMMPS data file header (parameters, atom count, atom types, box bounds) followed by `Atoms` rows (`id 1 x y z`).
- **`allatoms_g.dat`**: Empty file (opened and closed unused in `polyinon.f90`).
- **`surface.dat`**: Surviving atoms within `2.0` of any box boundary (`x y z grain_id label`).
- **`interface.dat`**: Surviving atoms with `nlabel == 2` (`x y z grain_id label`).
- **`dataseed.dat`**: Grain centers and Euler angles (`x y z theta phi psi`) for grains `2..nseed`.
- **`neighbseed.dat`**: Sorted periodic neighbor grain IDs and distances from grain 1.
- **`sizedistrib06.dat`**: Cumulative pre-overlap atom count after each grain (`grain_id ncrt`).
- **`percip.dat`**: Candidate quad-junction table (`index cell_x cell_y cell_z cell_id grain_count status`), where `status == 1` marks legal junctions and `-1` marks rejected overlaps.

## Tests

Run unit and integration tests (fast, skips the large `d=80.0` benchmark):

```bash
python -m unittest polycrystal/test_polycrystal.py
```
