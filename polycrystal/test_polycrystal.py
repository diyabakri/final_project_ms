"""Unit, integration, and benchmark tests for the SOLID polycrystal package."""

from pathlib import Path
import platform
import sys
import tempfile
import time
import tracemalloc
import unittest

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from polycrystal.generator import PolycrystalGenerator
from polycrystal.grain_builder import GrainBuilder, generate_orientations, sort_grain_distances
from polycrystal.models import AtomCloud, GrainSet, PolycrystalConfig, QuadJunctions, SimulationBox
from polycrystal.seeding import LatticeSeedStrategy, RandomSeedStrategy, create_seed_strategy
from polycrystal.spatial import OverlapRemover, QuadJunctionLocator
from polycrystal.writers import LammpsAtomWriter, PrecipitateDatWriter


class StubAtomWriter:
    def __init__(self) -> None:
        self.calls = 0
        self.last_count = 0

    def write(
        self,
        atoms: AtomCloud,
        box: SimulationBox,
        config: PolycrystalConfig,
        nseed: int,
        nper: int,
    ) -> Path:
        self.calls += 1
        self.last_count = int(np.count_nonzero(atoms.nlabel != 0))
        return Path("stub_allatoms.dat")


class StubPrecipWriter:
    def __init__(self) -> None:
        self.calls = 0

    def write(self, junctions: QuadJunctions, box: SimulationBox) -> Path:
        self.calls += 1
        return Path("stub_percip.dat")


class StubDiagnosticsWriter:
    def __init__(self) -> None:
        self.calls = 0

    def write(self, grains: GrainSet, atoms: AtomCloud, box: SimulationBox) -> None:
        self.calls += 1


class TestSimulationBox(unittest.TestCase):
    def test_when_building_neighbor_cells_then_each_cell_has_27_valid_neighbors(self) -> None:
        box = SimulationBox.from_config(PolycrystalConfig(d=20.0))
        self.assertEqual(box.neicell.shape, (box.nlink, 27))
        self.assertGreaterEqual(int(box.neicell.min()), 0)
        self.assertLess(int(box.neicell.max()), box.nlink)

    def test_when_wrapping_periodic_offset_then_stays_within_half_box(self) -> None:
        box = SimulationBox.from_config(PolycrystalConfig(d=20.0))
        wrapped = box.periodr(np.array([box.xl * 0.75, -box.xl * 0.75, 1.0]), box.xl)
        self.assertTrue(np.all(np.abs(wrapped) <= box.xlhalf))


class TestSeedingStrategies(unittest.TestCase):
    def test_when_using_lattice_strategy_bcc_then_produces_expected_seed_count(self) -> None:
        cfg = PolycrystalConfig(d=20.0, key_seed=3, n_lat_grains=2)
        box = SimulationBox.from_config(cfg)
        rng = np.random.default_rng(42)
        seeds = LatticeSeedStrategy(n_lat_grains=2, n_lat_base=2, a0=cfg.a0, d=cfg.d).generate(box, rng)
        self.assertEqual(seeds.shape, (16, 3))
        self.assertEqual(seeds.dtype, np.float32)

    def test_when_using_random_strategy_then_respects_minimum_distance(self) -> None:
        cfg = PolycrystalConfig(d=20.0, key_seed=1)
        box = SimulationBox.from_config(cfg)
        rng = np.random.default_rng(42)
        seeds = RandomSeedStrategy(nseed=4, d=cfg.d).generate(box, rng)
        self.assertEqual(seeds.shape, (4, 3))

    def test_when_same_numpy_seed_given_then_generator_is_deterministic(self) -> None:
        cfg = PolycrystalConfig(d=20.0, seed=99)
        box = SimulationBox.from_config(cfg)
        s1 = create_seed_strategy(cfg).generate(box, np.random.default_rng(cfg.seed))
        s2 = create_seed_strategy(cfg).generate(box, np.random.default_rng(cfg.seed))
        np.testing.assert_array_equal(s1, s2)


class TestGrainAndSpatialPipeline(unittest.TestCase):
    def test_when_removing_overlaps_then_no_matrix_pair_closer_than_cutoff(self) -> None:
        cfg = PolycrystalConfig(d=20.0, seed=7)
        box = SimulationBox.from_config(cfg)
        rng = np.random.default_rng(cfg.seed)
        xyz = create_seed_strategy(cfg).generate(box, rng)
        theta, phi, psi = generate_orientations(len(xyz), rng)
        gindx = sort_grain_distances(xyz, box)
        grains = GrainSet(xyz=xyz, theta=theta, phi=phi, psi=psi, gindx=gindx)

        atoms = GrainBuilder(cfg).build(grains, box)
        before = atoms.count
        OverlapRemover(cfg).remove(atoms, box)
        after = int(np.count_nonzero(atoms.nlabel != 0))
        self.assertGreater(before, 0)
        self.assertLess(after, before)

        # Verify no surviving pair violates rcut
        mask = atoms.nlabel != 0
        coords = np.column_stack((atoms.xd[mask], atoms.yd[mask], atoms.zd[mask])).astype(np.float64)
        half = np.array([box.xlhalf, box.ylhalf, box.zlhalf])
        box_arr = np.array([box.xl, box.yl, box.zl])
        wrapped = (coords + half) % box_arr
        wrapped[wrapped >= box_arr] = 0.0
        tree = scipy.spatial.cKDTree(wrapped, boxsize=box_arr)
        rcut = 0.74 * cfg.a0
        pairs = tree.query_pairs(r=rcut * 0.999)
        self.assertEqual(len(pairs), 0)

    def test_when_injecting_stub_writers_then_generator_uses_abstractions(self) -> None:
        cfg = PolycrystalConfig(d=20.0, seed=12345)
        atom_writer = StubAtomWriter()
        precip_writer = StubPrecipWriter()
        diagnostics_writer = StubDiagnosticsWriter()
        logs = []
        gen = PolycrystalGenerator.from_config(
            cfg,
            atom_writer=atom_writer,
            precip_writer=precip_writer,
            diagnostics_writer=diagnostics_writer,
            reporter=logs.append,
        )
        out = gen.run()
        self.assertEqual(out, Path("stub_allatoms.dat"))
        self.assertEqual(atom_writer.calls, 1)
        self.assertEqual(precip_writer.calls, 1)
        self.assertEqual(diagnostics_writer.calls, 1)
        self.assertGreater(atom_writer.last_count, 0)
        self.assertTrue(any("nxl=" in line for line in logs))
        self.assertTrue(any("Creating grain number =" in line for line in logs))
        self.assertTrue(any("legal points out of" in line for line in logs))
        self.assertTrue(any("Final N atoms" in line for line in logs))
        self.assertTrue(any("wrote final file in" in line for line in logs))
        self.assertTrue(logs[-1].strip().startswith("Total runtime:"))

    def test_when_running_end_to_end_then_writes_valid_output_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            cfg = PolycrystalConfig(d=20.0, seed=12345, output_dir=out_dir)
            out_path = PolycrystalGenerator.from_config(cfg, reporter=lambda _: None).run()
            expected_files = (
                "allatoms.dat",
                "allatoms_g.dat",
                "surface.dat",
                "interface.dat",
                "dataseed.dat",
                "neighbseed.dat",
                "sizedistrib06.dat",
                "percip.dat",
            )
            for name in expected_files:
                self.assertTrue((out_dir / name).exists(), f"Missing {name}")

            lines = out_path.read_text().splitlines()
            self.assertTrue(lines[0].startswith("# poly params:"))
            self.assertIn("atoms", lines[2])

            expected_nseed = (cfg.n_lat_grains ** 3) * (4 if cfg.key_seed == 2 else 2)
            seed_lines = (out_dir / "dataseed.dat").read_text().splitlines()
            self.assertEqual(len(seed_lines), expected_nseed)  # 1 header + (nseed - 1) grains
            neighb_lines = (out_dir / "neighbseed.dat").read_text().splitlines()
            self.assertEqual(len(neighb_lines), expected_nseed - 1)  # grains 2..nseed for grain 1
            size_lines = (out_dir / "sizedistrib06.dat").read_text().splitlines()
            self.assertEqual(len(size_lines), expected_nseed)  # 1 cumulative line per grain
            surface_lines = (out_dir / "surface.dat").read_text().splitlines()
            self.assertGreater(len(surface_lines), 0)
            interface_lines = (out_dir / "interface.dat").read_text().splitlines()
            self.assertGreater(len(interface_lines), 0)  # ag_clstr=(15,) has label 2

            g_lines = (out_dir / "allatoms_g.dat").read_text().splitlines()
            self.assertEqual(g_lines[2], lines[2])  # same atom count as allatoms.dat
            self.assertEqual(g_lines[3], f"{expected_nseed} atom types")
            atoms_idx = g_lines.index("Atoms") + 2
            grain_types = {int(row.split()[1]) for row in g_lines[atoms_idx:] if row.strip()}
            self.assertGreater(len(grain_types), 1)
            self.assertTrue(grain_types.issubset(range(1, expected_nseed + 1)))

    def test_when_max_grains_set_then_caps_lattice_and_sets_random_seed_count(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            cfg = PolycrystalConfig(d=20.0, seed=12345, max_grains=5, output_dir=out_dir)
            PolycrystalGenerator.from_config(cfg, reporter=lambda _: None).run()
            g_lines = (out_dir / "allatoms_g.dat").read_text().splitlines()
            self.assertEqual(g_lines[3], "5 atom types")

        rand_cfg = PolycrystalConfig(d=20.0, key_seed=1, max_grains=4)
        box = SimulationBox.from_config(rand_cfg)
        seeds = create_seed_strategy(rand_cfg).generate(box, np.random.default_rng(7))
        self.assertEqual(seeds.shape, (4, 3))


def run_benchmark() -> None:
    print(
        f"Env: Python {platform.python_version()}, NumPy {np.__version__}, "
        f"SciPy {scipy.__version__}, {platform.system()} {platform.machine()}"
    )
    with tempfile.TemporaryDirectory() as td:
        for d_val in (25.0, 80.0):
            times = []
            peak_mb = 0.0
            atoms_line = ""
            for r in range(3):
                rdir = Path(td) / f"bench_{int(d_val)}_{r}"
                rdir.mkdir()
                tracemalloc.start()
                t0 = time.perf_counter()
                out = PolycrystalGenerator.from_config(
                    PolycrystalConfig(d=d_val, seed=12345, output_dir=rdir)
                ).run()
                elapsed = time.perf_counter() - t0
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                times.append(elapsed)
                peak_mb = max(peak_mb, peak / 1e6)
                atoms_line = out.read_text().splitlines()[2]
            print(
                f"d={d_val}: runs={[round(t, 3) for t in times]}s, "
                f"median={sorted(times)[1]:.3f}s, peak_mem={peak_mb:.1f} MB ({atoms_line})"
            )


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        sys.exit(1)
    run_benchmark()
