"""Non-blocking QThreadPool workers for each simulation pipeline stage."""

from __future__ import annotations

from pathlib import Path
import os
import subprocess
import sys
import threading
import time

from PyQt6.QtCore import QObject, QRunnable, pyqtSignal

from grain_analysis.config import AnalysisConfig
from grain_analysis.pipeline import run_analysis
from gui.models import MobileDislocationJob
from mobile_dislocations.models import MobileDislocationConfig
from mobile_dislocations.pipeline import MobileDislocationPipeline
from polycrystal.generator import PolycrystalGenerator
from polycrystal.models import PolycrystalConfig


class WorkerSignals(QObject):
    log_line = pyqtSignal(str)
    finished = pyqtSignal(str, str)  # (stage_name, primary_output_path)
    failed = pyqtSignal(str, str)  # (stage_name, error_message)


class BaseStageWorker(QRunnable):
    """Base worker with thread-safe cancellation hook."""

    def __init__(self, stage_name: str) -> None:
        super().__init__()
        self.stage_name = stage_name
        self.signals = WorkerSignals()
        self._cancel_event = threading.Event()
        self._process: subprocess.Popen[str] | None = None

    def cancel(self) -> None:
        self._cancel_event.set()
        proc = self._process
        if proc is not None and proc.poll() is None:
            proc.terminate()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()


class PolycrystalWorker(BaseStageWorker):
    def __init__(self, config: PolycrystalConfig) -> None:
        super().__init__("polycrystal")
        self._config = config

    def run(self) -> None:
        try:
            self._config.output_dir.mkdir(parents=True, exist_ok=True)
            self.signals.log_line.emit(f"[Polycrystal] Starting in {self._config.output_dir}")
            generator = PolycrystalGenerator.from_config(
                self._config,
                reporter=lambda msg: self.signals.log_line.emit(msg.strip()),
            )
            out_path = generator.run()
            self.signals.finished.emit(self.stage_name, str(out_path))
        except Exception as exc:
            self.signals.failed.emit(self.stage_name, str(exc))


class IntersectionsWorker(BaseStageWorker):
    """Runs intersections.mod_dump in a subprocess to isolate module globals and cwd."""

    def __init__(self, argv: list[str], output_dir: Path, project_root: Path) -> None:
        super().__init__("intersections")
        self._argv = argv
        self._output_dir = Path(output_dir)
        self._project_root = Path(project_root)

    def run(self) -> None:
        t0 = time.perf_counter()
        try:
            self._output_dir.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-u", "-m", "intersections.mod_dump", *self._argv]
            self.signals.log_line.emit(f"[Intersections] $ {' '.join(cmd)}")

            env = dict(os.environ)
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                f"{self._project_root}{os.pathsep}{existing_pp}"
                if existing_pp
                else str(self._project_root)
            )

            self._process = subprocess.Popen(
                cmd,
                cwd=str(self._output_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            assert self._process.stdout is not None
            for line in self._process.stdout:
                self.signals.log_line.emit(line.rstrip())
            rc = self._process.wait()

            if self.is_cancelled():
                self.signals.failed.emit(self.stage_name, "Cancelled by user.")
                return
            if rc != 0:
                self.signals.failed.emit(
                    self.stage_name, f"intersections exited with status {rc}. Check log."
                )
                return

            out_file = self._output_dir / "addiv.dat"
            if not out_file.is_file():
                self.signals.failed.emit(
                    self.stage_name,
                    f"intersections finished with 0 frames and did not create {out_file}. "
                    "Verify the input is a valid LAMMPS dump.",
                )
                return

            elapsed = time.perf_counter() - t0
            self.signals.log_line.emit(f"[Intersections] Done in {elapsed:.2f}s -> {out_file}")
            self.signals.finished.emit(self.stage_name, str(out_file))
        except Exception as exc:
            self.signals.failed.emit(self.stage_name, str(exc))


class GrainAnalysisWorker(BaseStageWorker):
    def __init__(self, configs: list[AnalysisConfig]) -> None:
        super().__init__("grain_analysis")
        self._configs = configs

    def run(self) -> None:
        t0 = time.perf_counter()
        try:
            total = len(self._configs)
            for idx, cfg in enumerate(self._configs, start=1):
                if self.is_cancelled():
                    self.signals.failed.emit(self.stage_name, "Cancelled by user.")
                    return
                self.signals.log_line.emit(
                    f"[Grain Analysis] Batch {idx}/{total}: {cfg.input_pattern} "
                    f"(steps {cfg.start_step}..{cfg.end_step})"
                )
                summaries = run_analysis(cfg)
                for s in summaries:
                    self.signals.log_line.emit(
                        f"  step={s.step} atoms={s.n_atoms} grains={s.n_grains} "
                        f"dislocations={s.n_dislocation_clusters} "
                        f"gbs={s.n_grain_boundaries} tjs={s.n_triple_junctions}"
                    )

            out_dir = self._configs[-1].output_dir
            elapsed = time.perf_counter() - t0
            self.signals.log_line.emit(f"[Grain Analysis] Completed in {elapsed:.2f}s -> {out_dir}")
            self.signals.finished.emit(self.stage_name, str(out_dir))
        except ModuleNotFoundError as exc:
            self.signals.failed.emit(
                self.stage_name,
                f"Missing dependency: {exc}. Install 'ovito' in this Python environment to run Grain Analysis.",
            )
        except Exception as exc:
            self.signals.failed.emit(self.stage_name, str(exc))


class MobileDislocationWorker(BaseStageWorker):
    """Runs mobile_dislocations pipeline off the GUI thread with cancellation."""

    def __init__(self, job: MobileDislocationJob, config: MobileDislocationConfig) -> None:
        super().__init__("mobile_dislocations")
        self._job = job
        self._config = config

    def run(self) -> None:
        t0 = time.perf_counter()
        try:
            pipeline = MobileDislocationPipeline(
                config=self._config,
                reporter=lambda msg: self.signals.log_line.emit(f"[Mobile Dislocations] {msg}"),
                is_cancelled=self.is_cancelled,
            )
            if self._job.mode == "single":
                counts = pipeline.run_single(
                    Path(self._job.initial_file),
                    Path(self._job.final_file),
                    Path(self._job.output_file),
                )
                primary_out = Path(self._job.output_file)
            else:
                counts = pipeline.run_folder(Path(self._job.folder), mode=self._job.mode)
                primary_out = Path(self._job.folder) / "moving_dislocations_count.txt"

            elapsed = time.perf_counter() - t0
            self.signals.log_line.emit(
                f"[Mobile Dislocations] Processed {len(counts)} pair(s) in {elapsed:.2f}s -> {primary_out}"
            )
            self.signals.finished.emit(self.stage_name, str(primary_out))
        except Exception as exc:
            self.signals.failed.emit(self.stage_name, str(exc))
