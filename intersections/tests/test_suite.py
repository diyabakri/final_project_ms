"""Unit and parity tests for src_python_opt (TDD).

Covers core math, geometry/PBC, neighbor search, LAMMPS I/O,
defect insertion (without Lehmer RNG), analysis modules, CLI parsers,
and absence of lehmer_rng references.
"""

from __future__ import annotations

import io
import math
import os
import pathlib
import tempfile
import unittest

import numpy as np


def _make_simple_fcc_dump(nx: int = 4, ny: int = 4, nz: int = 4, a: float = 3.6) -> str:
    """Generate a synthetic LAMMPS dump string for a simple cubic/FCC-like box."""
    coords = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                coords.append((ix * a + 0.5, iy * a + 0.5, iz * a + 0.5))
    natoms = len(coords)
    lx, ly, lz = nx * a, ny * a, nz * a
    lines = [
        "ITEM: TIMESTEP",
        "1000",
        "ITEM: NUMBER OF ATOMS",
        str(natoms),
        "ITEM: BOX BOUNDS pp pp pp",
        f"0.0 {lx:.6f}",
        f"0.0 {ly:.6f}",
        f"0.0 {lz:.6f}",
        "ITEM: ATOMS type id x y z c_cnt c_cna vx vy vz mol",
    ]
    for idx, (x, y, z) in enumerate(coords, start=1):
        atype = 1 if idx % 7 != 0 else 2
        cnt = 3.0 + (idx % 10) * 0.5
        cna = 1 if idx % 3 != 0 else 2
        vx, vy, vz = 0.1 * (idx % 5), -0.05 * (idx % 3), 0.02 * (idx % 7)
        mol = (idx % 4) + 1
        lines.append(
            f"{atype} {idx} {x:.4f} {y:.4f} {z:.4f} {cnt:.2f} {cna} {vx:.4f} {vy:.4f} {vz:.4f} {mol}"
        )
    return "\n".join(lines) + "\n"


class TestNoLehmerRNG(unittest.TestCase):
    """Ensure lehmer_rng is completely removed from src_python_opt."""

    def test_lehmer_rng_file_does_not_exist(self) -> None:
        pkg_dir = pathlib.Path(__file__).resolve().parent.parent
        self.assertFalse((pkg_dir / "lehmer_rng.py").exists())

    def test_no_lehmer_references_in_package(self) -> None:
        pkg_dir = pathlib.Path(__file__).resolve().parent.parent
        for py_file in pkg_dir.glob("*.py"):
            content = py_file.read_text(encoding="utf-8").lower()
            self.assertNotIn("lehmer", content, f"Found 'lehmer' in {py_file.name}")


class TestCoreUtilities(unittest.TestCase):
    """Tests for global_, phys_const, int_str, memory, parse_line_ml."""

    def test_int2str(self) -> None:
        from src_python_opt.int_str import int2str

        self.assertEqual(int2str(42), "42")
        self.assertEqual(int2str(0), "0")
        self.assertEqual(int2str(-7), "-7")

    def test_memory_realloc_reuses_same_shape(self) -> None:
        from src_python_opt.memory import realloc, realloc_i1d, realloc_r2d

        arr = realloc_r2d(None, 4, 3)
        self.assertEqual(arr.shape, (4, 3))
        self.assertEqual(arr.dtype, np.float32)
        same = realloc_r2d(arr, 4, 3)
        self.assertIs(same, arr)
        resized = realloc_r2d(arr, 5, 3)
        self.assertEqual(resized.shape, (5, 3))
        self.assertIsNot(resized, arr)

        iarr = realloc_i1d(None, 10)
        self.assertEqual(iarr.dtype, np.int32)
        gen = realloc(iarr, 10)
        self.assertIs(gen, iarr)

    def test_parse_space_line(self) -> None:
        from src_python_opt import parse_line_ml

        tokens = parse_line_ml.parse_space_line("  ITEM:   BOX   BOUNDS  ")
        self.assertEqual(tokens, ["ITEM:", "BOX", "BOUNDS"])
        self.assertEqual(parse_line_ml.nwords, 3)
        self.assertEqual(parse_line_ml.parse_space_line("   "), [])
        self.assertEqual(parse_line_ml.nwords, 0)

    def test_constants(self) -> None:
        from src_python_opt import global_ as glb
        from src_python_opt import phys_const as pc

        self.assertAlmostEqual(glb.pi, math.pi, places=12)
        self.assertAlmostEqual(glb.rad2deg * glb.deg2rad, 1.0, places=12)
        self.assertAlmostEqual(pc.mass_fe, 55.845, places=6)


class TestMathModules(unittest.TestCase):
    """Tests for v3d, quicksort, mod_factorial, eigen3x3, spherical_harmonics, wigner."""

    def test_v3d_operations(self) -> None:
        from src_python_opt import v3d

        v = np.array([1.0, 1.0, 0.0], dtype=np.float32)
        self.assertAlmostEqual(v3d.v_len(v), math.sqrt(2.0), places=5)

        pol = v3d.xyz2pol(v)
        self.assertAlmostEqual(float(pol[0]), math.sqrt(2.0), places=5)
        self.assertAlmostEqual(float(pol[1]), math.pi / 2.0, places=5)
        self.assertAlmostEqual(float(pol[2]), math.pi / 4.0, places=5)

        mat = np.array([[2.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]], dtype=np.float32)
        inv = v3d.M33INV(mat)
        np.testing.assert_allclose(inv, np.diag([0.5, 0.25, 0.2]), atol=1e-6)

        singular = np.zeros((3, 3), dtype=np.float32)
        np.testing.assert_array_equal(v3d.M33INV(singular), np.zeros((3, 3), dtype=np.float32))

        mv = v3d.v_matmult(mat, np.array([1.0, 2.0, 3.0], dtype=np.float32))
        np.testing.assert_allclose(mv, [2.0, 8.0, 15.0], atol=1e-5)

    def test_quicksort_with_companions(self) -> None:
        from src_python_opt.quicksort import quick_sort

        lst = np.array([5.0, 1.0, 4.0, 2.0, 3.0], dtype=np.float32)
        orderi = np.array([50, 10, 40, 20, 30], dtype=np.int32)
        orderr = np.array([5.5, 1.1, 4.4, 2.2, 3.3], dtype=np.float32)
        quick_sort(lst, orderi=orderi, orderr=orderr)
        np.testing.assert_array_equal(lst, [1.0, 2.0, 3.0, 4.0, 5.0])
        np.testing.assert_array_equal(orderi, [10, 20, 30, 40, 50])
        np.testing.assert_allclose(orderr, [1.1, 2.2, 3.3, 4.4, 5.5], atol=1e-6)

    def test_factorial_and_wigner(self) -> None:
        from src_python_opt.mod_factorial import factorial, init_factorial, factorial2
        from src_python_opt.wigner import THREEJ, SIXJ, XG, DTR

        self.assertEqual(factorial(0), 1)
        self.assertEqual(factorial(5), 120)
        self.assertEqual(factorial(10), 3628800)
        init_factorial()
        self.assertAlmostEqual(factorial2(3), 6.0 * (0.1 ** 3), places=12)

        # Wigner 3J(1,1,0; 0,0,0) = -1/sqrt(3) (doubled args: 2,2,0,0,0,0)
        self.assertAlmostEqual(THREEJ(2, 2, 0, 0, 0, 0), -1.0 / math.sqrt(3.0), places=10)
        self.assertAlmostEqual(DTR(2, 2, 2), math.sqrt(1.0 / 24.0), places=10)
        self.assertAlmostEqual(SIXJ(2, 2, 2, 2, 2, 2), 1.0 / 6.0, places=10)
        self.assertAlmostEqual(XG(2, 2, 2, -2, 0, 0), 1.0 / math.sqrt(3.0), places=10)

    def test_eigen3x3(self) -> None:
        from src_python_opt.eigen3x3 import get_eigen3x3, get_eigen3x3b

        mat = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 2.0]], dtype=np.float32)
        w = np.zeros(3, dtype=np.float32)
        v = np.zeros((3, 3), dtype=np.float32)
        get_eigen3x3(mat, w, v)
        expected = np.sort(np.linalg.eigvalsh(mat))[::-1]
        np.testing.assert_allclose(w, expected, atol=1e-5)

        w64 = np.zeros(3, dtype=np.float64)
        q64 = np.zeros((3, 3), dtype=np.float64)
        get_eigen3x3b(mat.astype(np.float64), w64, q64)
        np.testing.assert_allclose(w64, expected, atol=1e-5)

    def test_spherical_harmonics(self) -> None:
        from src_python_opt.spherical_harmonics import legendre_p, y_lm

        self.assertAlmostEqual(legendre_p(2, 0.5), -0.125, places=10)
        # Y_0^0 = 1 / sqrt(4*pi)
        y00 = y_lm(0, 0, 0.7, 1.2)
        self.assertAlmostEqual(y00.real, 1.0 / math.sqrt(4.0 * math.pi), places=10)
        self.assertAlmostEqual(y00.imag, 0.0, places=10)


class TestFramePBCAndNeighbors(unittest.TestCase):
    """Tests for frame PBC (including sign-bug fix), dump reader, and neighbors."""

    def test_v_minus_pbc_sign_both_directions(self) -> None:
        from src_python_opt import frame as fr

        fr.tilted = False
        fr.pbc = np.array([True, True, True])
        fr.box = np.array([10.0, 10.0, 10.0], dtype=np.float32)
        fr.boxo2 = fr.box / 2.0

        # dx = +8 -> wraps to -2
        res_pos = fr.v_minus(np.array([9.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
        np.testing.assert_allclose(res_pos, [-2.0, 0.0, 0.0], atol=1e-5)

        # dx = -8 -> wraps to +2 (this was broken in original src_python/frame.py!)
        res_neg = fr.v_minus(np.array([1.0, 0.0, 0.0]), np.array([9.0, 0.0, 0.0]))
        np.testing.assert_allclose(res_neg, [2.0, 0.0, 0.0], atol=1e-5)

        # Vectorized av_minus matches v_minus
        a1 = np.array([[9.0, 1.0, 5.0], [1.0, 9.0, 5.0]], dtype=np.float32)
        a2 = np.array([[1.0, 9.0, 5.0], [9.0, 1.0, 5.0]], dtype=np.float32)
        res_vec = fr.av_minus(a1, a2)
        np.testing.assert_allclose(res_vec, [[-2.0, 2.0, 0.0], [2.0, -2.0, 0.0]], atol=1e-5)

    def test_read_dump_and_neighbors(self) -> None:
        from src_python_opt import frame as fr
        from src_python_opt import frame_com as fc
        from src_python_opt import neighbors as nei
        from src_python_opt.read_dump_lmps import read_dump_file

        fc.kread_cnt = True
        fc.kread_cna = True
        fc.kread_mol = True
        fr.kread_vel = True

        dump_text = _make_simple_fcc_dump(4, 4, 4, a=3.6)
        feof = read_dump_file(io.StringIO(dump_text))
        self.assertFalse(feof)
        self.assertEqual(fr.natoms, 64)
        self.assertEqual(fr.iframetime, 1000)

        nei.rcell = 4.0
        nei.fill_cells()
        nei.fill_neilist()

        # Simple cubic lattice with spacing 3.6 has 6 nearest neighbors at distance 3.6
        n_found, fnei, fnr = nei.get_nneis(0, 6)
        self.assertEqual(n_found, 6)
        np.testing.assert_allclose(fnr, np.full(6, 3.6, dtype=np.float32), atol=1e-4)

        n_found_p, fnei_p, fnr_p = nei.get_nneis_p(0, 6)
        self.assertEqual(n_found_p, 6)
        np.testing.assert_allclose(fnr_p, np.full(6, 3.6, dtype=np.float32), atol=1e-4)


class TestAnalysisAndDefects(unittest.TestCase):
    """Integration tests for compute modules and defect insertion."""

    def setUp(self) -> None:
        from src_python_opt import frame as fr
        from src_python_opt import frame_com as fc
        from src_python_opt import neighbors as nei
        from src_python_opt.read_dump_lmps import read_dump_file

        fc.kread_cnt = True
        fc.kread_cna = True
        fc.kread_mol = True
        fc.kavrg_cna = True
        fc.kavrg_cnt = True
        fc.kcalc_ptype = True
        fc.k_clstr = True
        fr.kread_vel = True
        fc.rc_avgcna = 4.0
        fc.rc_avgcnt = 4.0
        fc.rc_ptype = 4.0
        fc.p_type_target = 1
        fc.nreq_acnt = 6
        fc.kapower = 1

        dump_text = _make_simple_fcc_dump(5, 5, 5, a=3.6)
        read_dump_file(io.StringIO(dump_text))
        nei.rcell = 4.0
        nei.fill_cells()
        nei.fill_neilist()

    def test_avgcna_avgcnt_ptype_mixprof_ql(self) -> None:
        from src_python_opt import frame_com as fc
        from src_python_opt import comp_avgcna, comp_avgcnt, comp_ptype, comp_mix_prof
        from src_python_opt import comp_ql, comp_ql_com as cqc

        comp_avgcna.calc_avgcna()
        self.assertEqual(fc.a_cna.shape, (125,))

        comp_avgcnt.calc_avgcnt()
        self.assertTrue(np.all(fc.a_cnt > 0))
        self.assertTrue(np.all(fc.a_cntv > 0))

        comp_ptype.calc_ptype()
        self.assertTrue(np.all((fc.p_type >= 0.0) & (fc.p_type <= 1.0)))

        comp_mix_prof.prof_type = 1
        comp_mix_prof.prof_dr = 2.0
        comp_mix_prof.calc_mix_prof()
        self.assertEqual(int(comp_mix_prof.prof_a.sum() + comp_mix_prof.prof_na.sum()), 125)

        cqc.kcalc_ql = True
        cqc.kcalc_wl = True
        cqc.ql_req = 4
        cqc.wl_req = 4
        cqc.nreq_ql = 6
        comp_ql.pre_calc_ql(1)
        comp_ql.get_ql()
        self.assertEqual(cqc.ql.shape, (125, 4))
        self.assertTrue(np.all(cqc.ql[:, 3] >= 0.0))

    def test_dr_drn_hrdr(self) -> None:
        from src_python_opt import frame as fr
        from src_python_opt import comp_dr, comp_dr_com as cdc, comp_drn, comp_hrdr

        cdc.kcalc_dr = True
        cdc.dr_min = 0.01
        comp_dr.pre_calc_dr(2)
        # Perturb positions slightly
        rng = np.random.default_rng(42)
        fr.xp = fr.xp + rng.normal(0.0, 0.1, size=fr.xp.shape).astype(np.float32)
        comp_dr.calc_dr()
        self.assertTrue(np.all(cdc.drp >= 0.0))

        comp_drn.drn_min = 0.01
        comp_drn.calc_drn()
        self.assertEqual(comp_drn.sdrn.shape, (5, 5))

        comp_hrdr.nin_hrdr = 5
        comp_hrdr.hrdr_d = 2.0
        comp_hrdr.nhrdr_seek = 500
        comp_hrdr.no_filtr()
        comp_hrdr.get_hrdr(rng=np.random.default_rng(7))
        self.assertGreater(float(comp_hrdr.hrdr_n.sum()), 0.0)

    def test_cluster_and_addiv_and_addc(self) -> None:
        from src_python_opt import frame as fr
        from src_python_opt import frame_com as fc
        from src_python_opt import global_ as glb
        from src_python_opt import cluster, cluster_com, addiv, addc

        fc.mode_clstr.mode = cluster_com.cluster_mode_mol
        fc.mode_clstr.rc = 4.0
        fc.mode_clstr.saf = 0.0
        cluster_com.n_min_clstr = 1
        cluster.comp_cluster()
        self.assertGreaterEqual(fc.nclstr, 0)

        glb.power = 6.0
        addiv.naddi = 1
        addiv.naddv = 1
        addiv.cnt_max = 3.0
        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            try:
                os.chdir(tmp)
                addiv.do_addiv(rng=np.random.default_rng(123))
                self.assertTrue(os.path.exists("addiv.dat"))
            finally:
                os.chdir(cwd)

        addc.naddc = 1
        addc.ninc = 3
        addc.cnt_max = 4.0
        addc.key_gb = True
        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            try:
                os.chdir(tmp)
                addc.do_addc(rng=np.random.default_rng(123))
                self.assertTrue(os.path.exists("addc.dat"))
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
