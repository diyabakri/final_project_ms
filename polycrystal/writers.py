"""Output writer abstractions (ISP/DIP) and LAMMPS/precipitate file writers."""

from pathlib import Path
from typing import Protocol

import numpy as np

from .models import AtomCloud, GrainSet, PolycrystalConfig, QuadJunctions, SimulationBox


class AtomWriter(Protocol):
    def write(
        self,
        atoms: AtomCloud,
        box: SimulationBox,
        config: PolycrystalConfig,
        nseed: int,
        nper: int,
    ) -> Path:
        ...


class PrecipitateWriter(Protocol):
    def write(self, junctions: QuadJunctions, box: SimulationBox) -> Path:
        ...


class DiagnosticsWriter(Protocol):
    def write(self, grains: GrainSet, atoms: AtomCloud, box: SimulationBox) -> None:
        ...


class LammpsAtomWriter:
    def __init__(self, output_dir: Path, filename: str = "allatoms.dat") -> None:
        self._output_dir = Path(output_dir)
        self._filename = filename

    def write(
        self,
        atoms: AtomCloud,
        box: SimulationBox,
        config: PolycrystalConfig,
        nseed: int,
        nper: int,
    ) -> Path:
        mask = atoms.nlabel != 0
        ik = int(np.count_nonzero(mask))
        max_type = 3 if np.any(atoms.nlabel < 0) else (2 if np.any(atoms.nlabel == 2) else 1)

        self._output_dir.mkdir(parents=True, exist_ok=True)
        out_path = self._output_dir / self._filename
        header = (
            f"# poly params: d,dp= {config.d:.2f} {config.d_per:.2f} xyz= {box.xl:.2f} "
            f"a0= {config.a0:.2f} {config.ab0:.2f} np= {nper} {nseed}\n\n"
            f"{ik} atoms\n"
            f"{max_type} atom types\n"
            f"{-box.xlhalf:.4f} {box.xlhalf:.4f} xlo xhi\n"
            f"{-box.ylhalf:.4f} {box.ylhalf:.4f} ylo yhi\n"
            f"{-box.zlhalf:.4f} {box.zlhalf:.4f} zlo zhi\n\n"
            "Atoms\n\n"
        )

        xs = atoms.xd[mask].tolist()
        ys = atoms.yd[mask].tolist()
        zs = atoms.zd[mask].tolist()

        with out_path.open("w") as f:
            f.write(header)
            chunk_size = 50_000
            for start in range(0, ik, chunk_size):
                end = min(start + chunk_size, ik)
                lines = [
                    f"{idx:9d} {1:9d} {xs[j]:10.4f} {ys[j]:10.4f} {zs[j]:10.4f}\n"
                    for idx, j in enumerate(range(start, end), start=start + 1)
                ]
                f.write("".join(lines))
        return out_path


class PrecipitateDatWriter:
    def __init__(self, output_dir: Path, filename: str = "percip.dat") -> None:
        self._output_dir = Path(output_dir)
        self._filename = filename

    def write(self, junctions: QuadJunctions, box: SimulationBox) -> Path:
        self._output_dir.mkdir(parents=True, exist_ok=True)
        out_path = self._output_dir / self._filename
        lines = []
        for i in range(int(junctions.quadcell.size)):
            c0, c1, c2 = box.cell_coords(int(junctions.quadcell[i]))
            lines.append(
                f"{i + 1:4d} {c0:6d} {c1:6d} {c2:6d} "
                f"{junctions.quadcell[i]:8d} {junctions.quadcellg[i]:8d} "
                f"{junctions.quad_check[i]:8d}\n"
            )
        out_path.write_text("".join(lines))
        return out_path


class FortranDiagnosticsWriter:
    """Writes the auxiliary Fortran output files from polyinon.f90."""

    def __init__(self, output_dir: Path) -> None:
        self._output_dir = Path(output_dir)

    def write(self, grains: GrainSet, atoms: AtomCloud, box: SimulationBox) -> None:
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._write_dataseed(grains)
        self._write_neighbseed(grains)
        self._write_sizedistrib(atoms)
        self._write_atom_cuts(atoms, box)
        self._write_grain_colored_atoms(grains, atoms, box)

    def _write_grain_colored_atoms(
        self, grains: GrainSet, atoms: AtomCloud, box: SimulationBox
    ) -> None:
        mask = atoms.nlabel != 0
        ik = int(np.count_nonzero(mask))
        max_grain = int(atoms.ngrain[mask].max()) + 1 if ik > 0 else 1
        n_types = max(grains.count, max_grain, 1)

        out_path = self._output_dir / "allatoms_g.dat"
        header = (
            f"# grain-colored atoms for OVITO (atom_type = grain_id 1..{n_types})\n\n"
            f"{ik} atoms\n"
            f"{n_types} atom types\n"
            f"{-box.xlhalf:.4f} {box.xlhalf:.4f} xlo xhi\n"
            f"{-box.ylhalf:.4f} {box.ylhalf:.4f} ylo yhi\n"
            f"{-box.zlhalf:.4f} {box.zlhalf:.4f} zlo zhi\n\n"
            "Atoms\n\n"
        )

        xs = atoms.xd[mask].tolist()
        ys = atoms.yd[mask].tolist()
        zs = atoms.zd[mask].tolist()
        gs = (atoms.ngrain[mask] + 1).tolist()

        with out_path.open("w") as f:
            f.write(header)
            chunk_size = 50_000
            for start in range(0, ik, chunk_size):
                end = min(start + chunk_size, ik)
                lines = [
                    f"{idx:9d} {gs[j]:9d} {xs[j]:10.4f} {ys[j]:10.4f} {zs[j]:10.4f}\n"
                    for idx, j in enumerate(range(start, end), start=start + 1)
                ]
                f.write("".join(lines))

    def _write_dataseed(self, grains: GrainSet) -> None:
        lines = [" #  X    Y    Z    THETA    PHI     PSI\n"]
        for i in range(1, grains.count):
            x, y, z = grains.xyz[i]
            lines.append(
                f"{x:18.10f}{y:18.10f}{z:18.10f}"
                f"{grains.theta[i]:18.10f}{grains.phi[i]:18.10f}{grains.psi[i]:18.10f}\n"
            )
        (self._output_dir / "dataseed.dat").write_text("".join(lines))

    def _write_neighbseed(self, grains: GrainSet) -> None:
        if grains.count <= 1 or grains.gdist is None:
            (self._output_dir / "neighbseed.dat").write_text("")
            return
        lines = [
            f"{int(grains.gindx[0, j]) + 1:12d} {float(grains.gdist[0, j]):24.16f}\n"
            for j in range(1, grains.count)
        ]
        (self._output_dir / "neighbseed.dat").write_text("".join(lines))

    def _write_sizedistrib(self, atoms: AtomCloud) -> None:
        if atoms.grain_cum_counts is None:
            (self._output_dir / "sizedistrib06.dat").write_text("")
            return
        lines = [
            f"{i + 1:6d} {int(cnt):6d} \n"
            for i, cnt in enumerate(atoms.grain_cum_counts.tolist())
        ]
        (self._output_dir / "sizedistrib06.dat").write_text("".join(lines))

    def _write_atom_cuts(self, atoms: AtomCloud, box: SimulationBox) -> None:
        alive = atoms.nlabel != 0
        surface_mask = alive & (
            (np.abs(atoms.xd) > box.xlhalf - 2.0)
            | (np.abs(atoms.yd) > box.ylhalf - 2.0)
            | (np.abs(atoms.zd) > box.zlhalf - 2.0)
        )
        interface_mask = atoms.nlabel == 2
        self._write_cut_file(self._output_dir / "surface.dat", atoms, surface_mask)
        self._write_cut_file(self._output_dir / "interface.dat", atoms, interface_mask)

    @staticmethod
    def _write_cut_file(path: Path, atoms: AtomCloud, mask: np.ndarray) -> None:
        xs = atoms.xd[mask].tolist()
        ys = atoms.yd[mask].tolist()
        zs = atoms.zd[mask].tolist()
        gs = atoms.ngrain[mask].tolist()
        ls = atoms.nlabel[mask].tolist()
        lines = [
            f"{x:12.5E} {y:12.5E} {z:12.5E} {g + 1:3d} {lbl:1d} \n"
            for x, y, z, g, lbl in zip(xs, ys, zs, gs, ls)
        ]
        path.write_text("".join(lines))
