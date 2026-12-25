"""Coordinator for the headless polycrystal generation pipeline (SRP + DIP)."""

from pathlib import Path
import time
from typing import Callable

import numpy as np

from .grain_builder import (
    GrainBuilder,
    generate_orientations,
    sort_grain_distances_with_values,
)
from .models import GrainSet, PolycrystalConfig, SimulationBox
from .seeding import SeedStrategy, create_seed_strategy
from .spatial import OverlapRemover, QuadJunctionLocator
from .writers import (
    AtomWriter,
    DiagnosticsWriter,
    FortranDiagnosticsWriter,
    LammpsAtomWriter,
    PrecipitateDatWriter,
    PrecipitateWriter,
)


class PolycrystalGenerator:
    """Orchestrates seeding, grain construction, spatial filtering, and output writing."""

    def __init__(
        self,
        config: PolycrystalConfig,
        rng: np.random.Generator,
        seed_strategy: SeedStrategy,
        grain_builder: GrainBuilder,
        junction_locator: QuadJunctionLocator,
        overlap_remover: OverlapRemover,
        atom_writer: AtomWriter,
        precip_writer: PrecipitateWriter,
        diagnostics_writer: DiagnosticsWriter,
        reporter: Callable[[str], None] = print,
    ) -> None:
        self._config = config
        self._rng = rng
        self._seed_strategy = seed_strategy
        self._grain_builder = grain_builder
        self._junction_locator = junction_locator
        self._overlap_remover = overlap_remover
        self._atom_writer = atom_writer
        self._precip_writer = precip_writer
        self._diagnostics_writer = diagnostics_writer
        self._report = reporter

    @classmethod
    def from_config(
        cls,
        config: PolycrystalConfig | None = None,
        rng: np.random.Generator | None = None,
        seed_strategy: SeedStrategy | None = None,
        atom_writer: AtomWriter | None = None,
        precip_writer: PrecipitateWriter | None = None,
        diagnostics_writer: DiagnosticsWriter | None = None,
        reporter: Callable[[str], None] = print,
    ) -> "PolycrystalGenerator":
        cfg = config or PolycrystalConfig()
        return cls(
            config=cfg,
            rng=rng or np.random.default_rng(cfg.seed),
            seed_strategy=seed_strategy or create_seed_strategy(cfg, reporter=reporter),
            grain_builder=GrainBuilder(cfg),
            junction_locator=QuadJunctionLocator(cfg.mode_per_clr),
            overlap_remover=OverlapRemover(cfg),
            atom_writer=atom_writer or LammpsAtomWriter(cfg.output_dir),
            precip_writer=precip_writer or PrecipitateDatWriter(cfg.output_dir),
            diagnostics_writer=diagnostics_writer or FortranDiagnosticsWriter(cfg.output_dir),
            reporter=reporter,
        )

    def run(self) -> Path:
        t0 = time.perf_counter()
        box = SimulationBox.from_config(self._config)
        self._report(f" nxl= {box.nxl}")

        xyz = self._seed_strategy.generate(box, self._rng)
        if self._config.max_grains is not None and xyz.shape[0] > self._config.max_grains:
            xyz = xyz[: self._config.max_grains]
        theta, phi, psi = generate_orientations(int(xyz.shape[0]), self._rng)
        gindx, gdist = sort_grain_distances_with_values(xyz, box)
        grains = GrainSet(xyz=xyz, theta=theta, phi=phi, psi=psi, gindx=gindx, gdist=gdist)

        for i in range(grains.count):
            self._report(
                f" Creating grain number = {i + 1} "
                f"{float(grains.theta[i])} {float(grains.phi[i])} {float(grains.psi[i])}"
            )

        atoms = self._grain_builder.build(grains, box)
        junctions = self._junction_locator.locate(atoms, box, self._rng)
        self._report(f" found {junctions.nper} legal points out of {int(junctions.quadcell.size)}")
        self._precip_writer.write(junctions, box)

        self._overlap_remover.remove(atoms, box)
        self._diagnostics_writer.write(grains, atoms, box)
        out_path = self._atom_writer.write(atoms, box, self._config, grains.count, junctions.nper)

        final_atoms = int(np.count_nonzero(atoms.nlabel != 0))
        self._report(f"   Final N atoms {final_atoms}")
        self._report(f" wrote final file in {out_path.name}")
        self._report(f" Total runtime: {time.perf_counter() - t0:.3f} s")
        return out_path
