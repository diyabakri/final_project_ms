"""Unit tests for Cluster SSH/Slurm models, service, and GUI tab."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from gui.cluster.models import (
    ClusterConnectionConfig,
    RemoteEntry,
    SbatchJobSpec,
    SlurmJobRecord,
    format_file_size,
    load_cluster_profile,
    parse_sacct_output,
    parse_sbatch_job_id,
    parse_squeue_output,
    render_sbatch_script,
    save_cluster_profile,
    validate_connection_config,
)
from gui.cluster.sftp_service import SftpService
from gui.cluster.slurm_service import SlurmService
from gui.cluster.workers import TransferThread
from gui.models import ValidationError
from gui.ui.cluster_view import ClusterView
from gui.ui.main_window import MainWindow
from gui.ui.sftp_browser import SftpBrowserWidget


class FakeSSHClient:
    """In-memory SSHClientProtocol double for deterministic SlurmService tests."""

    def __init__(self) -> None:
        self.connected = False
        self.commands: list[str] = []
        self.uploaded: dict[str, bytes] = {}
        self.remote_files: dict[str, dict[str, bytes]] = {}
        self.responses: dict[str, tuple[int, str, str]] = {}

    def connect(self, config: ClusterConnectionConfig) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def is_connected(self) -> bool:
        return self.connected

    def exec_command(self, command: str, timeout: float = 30.0) -> tuple[int, str, str]:
        self.commands.append(command)
        for prefix, response in self.responses.items():
            if command.startswith(prefix):
                return response
        return (0, "", "")

    def ensure_remote_dir(self, remote_dir: str) -> None:
        self.remote_files.setdefault(remote_dir, {})

    def upload_bytes(self, content: bytes, remote_path: str) -> None:
        self.uploaded[remote_path] = content

    def upload_file(self, local_path: Path, remote_path: str, progress_cb=None) -> None:
        data = local_path.read_bytes()
        self.uploaded[remote_path] = data
        if progress_cb is not None:
            progress_cb(len(data) // 2, len(data))
            progress_cb(len(data), len(data))

    def list_remote_files(self, remote_dir: str) -> list[str]:
        return sorted(self.remote_files.get(remote_dir, {}).keys())

    def list_remote_dir(self, remote_dir: str) -> tuple[str, list[RemoteEntry]]:
        canonical = "/home/alice" if remote_dir in ("~", "") else remote_dir.rstrip("/") or "/"
        entries: list[RemoteEntry] = []
        prefix = "/" if canonical == "/" else canonical + "/"
        seen_dirs: set[str] = set()
        for folder in self.remote_files:
            if folder.startswith(prefix):
                rel = folder[len(prefix):]
                top = rel.split("/", 1)[0]
                if top and top not in seen_dirs:
                    seen_dirs.add(top)
                    entries.append(RemoteEntry(name=top, path=f"{prefix}{top}", is_dir=True))
        for fname, content in self.remote_files.get(canonical, {}).items():
            entries.append(
                RemoteEntry(name=fname, path=f"{prefix}{fname}", is_dir=False, size=len(content))
            )
        entries.sort(key=lambda e: (not e.is_dir, e.name.lower()))
        return canonical, entries

    def download_file(self, remote_path: str, local_path: Path, progress_cb=None) -> None:
        parent, name = remote_path.rsplit("/", 1)
        data = self.remote_files[parent][name]
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(data)
        if progress_cb is not None:
            progress_cb(len(data) // 2, len(data))
            progress_cb(len(data), len(data))


class TestClusterModels(unittest.TestCase):
    def test_valid_password_connection_passes(self) -> None:
        cfg = ClusterConnectionConfig(
            host="10.0.0.5",
            port=22,
            username="alice",
            auth_mode="password",
            password="secret",
            lammps_executable="/opt/lammps/bin/lmp_mpi",
            remote_output_dir="/scratch/alice/runs",
            local_output_dir=Path("output/cluster"),
        )
        validate_connection_config(cfg)

    def test_missing_password_raises_validation_error(self) -> None:
        cfg = ClusterConnectionConfig(
            host="10.0.0.5",
            username="alice",
            auth_mode="password",
            password="",
        )
        with self.assertRaises(ValidationError):
            validate_connection_config(cfg)

    def test_keypair_auth_validates_key_file_exists(self) -> None:
        cfg = ClusterConnectionConfig(
            host="cluster.example.edu",
            username="alice",
            auth_mode="keypair",
            key_path=Path("nonexistent_id_ed25519"),
        )
        with self.assertRaises(ValidationError):
            validate_connection_config(cfg)

        with tempfile.TemporaryDirectory() as tmp:
            key = Path(tmp) / "id_ed25519"
            key.write_text("dummy-key")
            valid_cfg = ClusterConnectionConfig(
                host="cluster.example.edu",
                username="alice",
                auth_mode="keypair",
                key_path=key,
            )
            validate_connection_config(valid_cfg)

    def test_invalid_port_and_empty_lammps_path_fail(self) -> None:
        bad_port = ClusterConnectionConfig(
            host="10.0.0.5", port=70000, username="alice", password="pw"
        )
        with self.assertRaises(ValidationError):
            validate_connection_config(bad_port)

        bad_lmp = ClusterConnectionConfig(
            host="10.0.0.5",
            username="alice",
            password="pw",
            lammps_executable="",
        )
        with self.assertRaises(ValidationError):
            validate_connection_config(bad_lmp)

    def test_render_sbatch_script_includes_slurm_and_lammps_directives(self) -> None:
        spec = SbatchJobSpec()
        script = render_sbatch_script(spec)
        self.assertTrue(script.startswith("#!/bin/bash\n"))
        self.assertIn("#SBATCH --job-name=grain_relax", script)
        self.assertIn("#SBATCH --nodes=1", script)
        self.assertIn("#SBATCH --ntasks-per-node=8", script)
        self.assertIn("#SBATCH --cpus-per-task=1", script)
        self.assertIn("#SBATCH --gres=gpu:8", script)
        self.assertIn("#SBATCH --gpus-per-node=8", script)
        self.assertIn("#SBATCH --time=04:00:00", script)
        self.assertIn("#SBATCH --output=relax.%j.out", script)
        self.assertIn("module load anaconda\nsource activate cuda", script)
        self.assertIn("export LAMMPS_EXE=/home/bakridi/cuda_dev/build_gpu_2/lmp", script)
        self.assertIn("export IN_FILE=/home/bakridi/cuda_dev/in.re", script)
        self.assertIn("export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}", script)
        self.assertIn(
            'mpirun --mca mtl ^ofi --mca btl self,vader,tcp --display-allocation '
            '--map-by core:OVERSUBSCRIBE --bind-to core:overload-allowed '
            '-np "${SLURM_NTASKS:-8}" -- "$LAMMPS_EXE" -sf gpu -pk gpu 8 -in "$IN_FILE"',
            script,
        )

    def test_render_sbatch_rejects_unsafe_job_name(self) -> None:
        spec = SbatchJobSpec(job_name="bad; rm -rf /", lammps_executable="lmp")
        with self.assertRaises(ValidationError):
            render_sbatch_script(spec)

    def test_parse_squeue_and_sacct_and_sbatch_outputs(self) -> None:
        self.assertEqual(parse_sbatch_job_id("Submitted batch job 98765\n"), "98765")
        with self.assertRaises(ValidationError):
            parse_sbatch_job_id("sbatch: error: Invalid partition")

        squeue_raw = (
            "1001|ni_min|RUNNING|compute|2|00:12:34|02:00:00|/scratch/alice/ni_min\n"
            "1002|ni_nvt|PENDING|gpu|1|00:00:00|04:00:00|/scratch/alice/ni_nvt\n"
        )
        jobs = parse_squeue_output(squeue_raw)
        self.assertEqual(len(jobs), 2)
        self.assertEqual(jobs[0].job_id, "1001")
        self.assertEqual(jobs[0].state, "RUNNING")
        self.assertEqual(jobs[1].work_dir, "/scratch/alice/ni_nvt")

        sacct_raw = (
            "1000|old_job|COMPLETED|compute|1|01:00:00|02:00:00|/scratch/alice/old\n"
            "1000.batch|batch|COMPLETED||1|01:00:00||/scratch/alice/old\n"
        )
        hist = parse_sacct_output(sacct_raw)
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist[0].job_id, "1000")

    def test_profile_persistence_never_writes_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prof = Path(tmp) / "cluster_profile.json"
            cfg = ClusterConnectionConfig(
                host="10.0.0.5",
                port=2222,
                username="alice",
                auth_mode="password",
                password="top-secret-password",
                key_passphrase="secret-passphrase",
                lammps_executable="/usr/local/bin/lmp",
                remote_output_dir="/scratch/alice",
                local_output_dir=Path("output/cluster"),
            )
            save_cluster_profile(cfg, prof)
            raw = json.loads(prof.read_text(encoding="utf-8"))
            self.assertNotIn("password", raw)
            self.assertNotIn("key_passphrase", raw)

            loaded = load_cluster_profile(prof)
            self.assertEqual(loaded.host, "10.0.0.5")
            self.assertEqual(loaded.port, 2222)
            self.assertEqual(loaded.password, "")
            self.assertEqual(loaded.lammps_executable, "/usr/local/bin/lmp")


class TestSlurmService(unittest.TestCase):
    def setUp(self) -> None:
        self.ssh = FakeSSHClient()
        self.service = SlurmService(self.ssh)
        self.cfg = ClusterConnectionConfig(
            host="10.0.0.5",
            username="alice",
            auth_mode="password",
            password="pw",
            lammps_executable="/opt/lammps/bin/lmp",
            remote_output_dir="/scratch/alice/runs",
        )
        self.service.connect(self.cfg)

    def test_submit_uploads_script_and_files_and_returns_job_id(self) -> None:
        self.ssh.responses["cd "] = (0, "Submitted batch job 4242\n", "")
        with tempfile.TemporaryDirectory() as tmp:
            in_file = Path(tmp) / "in.lammps"
            data_file = Path(tmp) / "system.data"
            in_file.write_text("units metal\n")
            data_file.write_text("LAMMPS data\n")

            spec = SbatchJobSpec(
                job_name="ni_equil",
                lammps_executable=self.cfg.lammps_executable,
                input_filename="in.lammps",
            )
            result = self.service.submit_job(
                config=self.cfg,
                spec=spec,
                script_text=render_sbatch_script(spec),
                local_files=[in_file, data_file],
                remote_subdir="ni_equil_run1",
            )
            self.assertEqual(result.job_id, "4242")
            self.assertEqual(result.remote_dir, "/scratch/alice/runs/ni_equil_run1")
            self.assertIn("/scratch/alice/runs/ni_equil_run1/ni_equil.sbatch", self.ssh.uploaded)
            self.assertIn("/scratch/alice/runs/ni_equil_run1/in.lammps", self.ssh.uploaded)
            self.assertIn("/scratch/alice/runs/ni_equil_run1/system.data", self.ssh.uploaded)

    def test_cancel_job_validates_job_id(self) -> None:
        self.service.cancel_job("4242")
        self.assertTrue(any("scancel 4242" in cmd for cmd in self.ssh.commands))
        with self.assertRaises(ValidationError):
            self.service.cancel_job("4242; rm -rf /")

    def test_download_outputs_writes_remote_files_locally(self) -> None:
        remote_dir = "/scratch/alice/runs/ni_equil"
        self.ssh.remote_files[remote_dir] = {
            "log.lammps": b"Loop time of 1.23\n",
            "slurm-4242.out": b"Done\n",
        }
        with tempfile.TemporaryDirectory() as tmp:
            downloaded = self.service.download_job_outputs(remote_dir, Path(tmp))
            self.assertEqual(len(downloaded), 2)
            self.assertTrue((Path(tmp) / "log.lammps").is_file())
            self.assertTrue((Path(tmp) / "slurm-4242.out").is_file())

            single_target = Path(tmp) / "single" / "log.lammps"
            saved = self.service.download_job_file(remote_dir, "log.lammps", single_target)
            self.assertEqual(saved, single_target)
            self.assertEqual(single_target.read_text(encoding="utf-8"), "Loop time of 1.23\n")

    def test_fetch_job_log_defaults_to_2000_lines(self) -> None:
        self.ssh.responses["tail -n 2000"] = (0, "step 100\nstep 200\n", "")
        out = self.service.fetch_job_log("/scratch/alice/run1", "log.lammps")
        self.assertIn("step 200", out)
        self.assertTrue(any(cmd.startswith("tail -n 2000 ") for cmd in self.ssh.commands))


class TestClusterWindowIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_main_window_has_cluster_tab_with_four_subtabs(self) -> None:
        win = MainWindow()
        try:
            win.select_stage(4)
            self.assertEqual(win.current_stage_index(), 4)
            self.assertEqual(win.cluster_view.subtabs.count(), 4)
            self.assertFalse(win.cluster_view.browse_remote_out_btn.isEnabled())
            self.assertFalse(win.cluster_view.browse_lammps_btn.isEnabled())
            self.assertTrue(win._log.isHidden())
            self.assertTrue(win.cluster_view.advanced_panel.isHidden())

            win.cluster_view.advanced_toggle_btn.setChecked(True)
            self.assertFalse(win.cluster_view.advanced_panel.isHidden())

            win.cluster_view.keypair_radio.setChecked(True)
            self.assertFalse(win.cluster_view.password_edit.isEnabled())
            self.assertTrue(win.cluster_view.password_edit.isHidden())
            self.assertTrue(win.cluster_view.key_path.isEnabled())
            self.assertFalse(win.cluster_view.key_path.isHidden())

            win.cluster_view.job_name_edit.setText("cu_test_nvt")
            win.cluster_view.regenerate_sbatch_preview()
            self.assertIn("#SBATCH --job-name=cu_test_nvt", win.cluster_view.sbatch_editor.toPlainText())
            self.assertEqual(win.cluster_view.jobs_table.columnCount(), 5)
        finally:
            win.close()

    def test_cluster_view_auto_saves_and_reloads_connection_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            profile = Path(tmp) / "cluster.json"
            view1 = ClusterView(service=SlurmService(FakeSSHClient()), profile_path=profile)
            view1.host_edit.setText("10.20.30.40")
            view1.port_spin.setValue(2222)
            view1.user_edit.setText("bakridi")
            view1.keypair_radio.setChecked(True)
            view1.lammps_exec_edit.setText("/home/bakridi/cuda_dev/build_gpu_2/lmp")
            view1.remote_out_edit.setText("/home/bakridi/cuda_dev")
            view1.shutdown()

            view2 = ClusterView(service=SlurmService(FakeSSHClient()), profile_path=profile)
            try:
                self.assertEqual(view2.host_edit.text(), "10.20.30.40")
                self.assertEqual(view2.port_spin.value(), 2222)
                self.assertEqual(view2.user_edit.text(), "bakridi")
                self.assertTrue(view2.keypair_radio.isChecked())
                self.assertEqual(view2.lammps_exec_edit.text(), "/home/bakridi/cuda_dev/build_gpu_2/lmp")
                self.assertEqual(view2.remote_out_edit.text(), "/home/bakridi/cuda_dev")
            finally:
                view2.shutdown()


class TestSftpService(unittest.TestCase):
    def setUp(self) -> None:
        self.ssh = FakeSSHClient()
        self.ssh.connected = True
        self.sftp = SftpService(self.ssh)

    def test_list_dir_returns_directories_first_and_formats_size(self) -> None:
        self.ssh.remote_files["/home/alice"] = {"b.txt": b"12345", "a.dat": b"x"}
        self.ssh.remote_files["/home/alice/runs"] = {}
        canonical, entries = self.sftp.list_dir("~")
        self.assertEqual(canonical, "/home/alice")
        self.assertEqual([e.name for e in entries], ["runs", "a.dat", "b.txt"])
        self.assertTrue(entries[0].is_dir)
        self.assertEqual(format_file_size(512), "512 B")
        self.assertEqual(format_file_size(2048), "2.0 KB")

    def test_upload_files_and_make_dir_validate_inputs(self) -> None:
        created = self.sftp.make_dir("/home/alice", "new_run")
        self.assertEqual(created, "/home/alice/new_run")
        self.assertIn("/home/alice/new_run", self.ssh.remote_files)

        with self.assertRaises(ValidationError):
            self.sftp.make_dir("/home/alice", "bad/name")

        with tempfile.TemporaryDirectory() as tmp:
            f1 = Path(tmp) / "atoms.dat"
            f1.write_text("hello")
            uploaded = self.sftp.upload_files([f1], "/home/alice/new_run")
            self.assertEqual(uploaded, ["/home/alice/new_run/atoms.dat"])
            self.assertEqual(self.ssh.uploaded["/home/alice/new_run/atoms.dat"], b"hello")

            with self.assertRaises(FileNotFoundError):
                self.sftp.upload_files([Path(tmp) / "missing.dat"], "/home/alice")

    def test_download_dir_downloads_nested_files(self) -> None:
        self.ssh.remote_files["/home/alice/run1"] = {"log.lammps": b"ok"}
        self.ssh.remote_files["/home/alice/run1/sub"] = {"dump.0": b"atoms"}
        events: list[tuple[int, int, str]] = []
        with tempfile.TemporaryDirectory() as tmp:
            saved = self.sftp.download_dir(
                "/home/alice/run1", Path(tmp), progress_cb=lambda t, tot, n: events.append((t, tot, n))
            )
            self.assertEqual(len(saved), 2)
            self.assertEqual((Path(tmp) / "log.lammps").read_bytes(), b"ok")
            self.assertEqual((Path(tmp) / "sub" / "dump.0").read_bytes(), b"atoms")
            self.assertGreater(len(events), 0)
            self.assertEqual(events[-1][:2], (7, 7))

    def test_transfer_thread_runs_off_main_thread_and_updates_progress_bars(self) -> None:
        _app = QApplication.instance() or QApplication([])
        worker_tid: list[int] = []
        progress_seen: list[tuple[str, int, int, str]] = []
        done_seen: list[tuple[str, object]] = []

        def _work(cb) -> str:
            worker_tid.append(threading.get_ident())
            cb(50, 100, "atoms.dat")
            cb(100, 100, "atoms.dat")
            return "ok"

        thread = TransferThread("upload", _work, min_interval_s=0.0)
        thread.progress.connect(lambda op, t, tot, lbl: progress_seen.append((op, t, tot, lbl)))
        thread.succeeded.connect(lambda op, res: done_seen.append((op, res)))
        thread.start()
        self.assertTrue(thread.wait(3000))
        _app.processEvents()

        self.assertEqual(len(worker_tid), 1)
        self.assertNotEqual(worker_tid[0], threading.get_ident())
        self.assertEqual(done_seen, [("upload", "ok")])
        self.assertEqual(progress_seen[-1], ("upload", 100, 100, "atoms.dat"))

        browser = SftpBrowserWidget(self.sftp)
        try:
            browser._on_transfer_progress("upload", 50, 100, "atoms.dat")
            self.assertEqual(browser.upload_progress_bar.value(), 50)
            self.assertIn("Uploading atoms.dat", browser.upload_progress_lbl.text())

            browser._on_transfer_progress("download", 75, 100, "dump.0")
            self.assertEqual(browser.download_progress_bar.value(), 75)
            self.assertIn("Downloading dump.0", browser.download_progress_lbl.text())
        finally:
            browser.shutdown()
            browser.close()


if __name__ == "__main__":
    unittest.main()
