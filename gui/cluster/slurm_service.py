"""Slurm cluster workflow service built over SSHClientProtocol."""

from __future__ import annotations

import posixpath
import shlex
from datetime import datetime
from pathlib import Path

from gui.cluster.models import (
    ClusterConnectionConfig,
    SbatchJobSpec,
    SlurmJobRecord,
    SubmittedJob,
    parse_sacct_output,
    parse_sbatch_job_id,
    parse_squeue_output,
    validate_connection_config,
    validate_job_id,
)
from gui.cluster.ssh_client import SSHClientProtocol


class SlurmService:
    """Coordinates SSH file transfer and Slurm CLI commands."""

    def __init__(self, ssh: SSHClientProtocol) -> None:
        self._ssh = ssh

    @property
    def ssh(self) -> SSHClientProtocol:
        return self._ssh

    def connect(self, config: ClusterConnectionConfig) -> None:
        validate_connection_config(config)
        self._ssh.connect(config)

    def disconnect(self) -> None:
        self._ssh.disconnect()

    def is_connected(self) -> bool:
        return self._ssh.is_connected()

    def test_environment(self, config: ClusterConnectionConfig) -> str:
        rc_sb, out_sb, err_sb = self._ssh.exec_command("command -v sbatch")
        if rc_sb != 0:
            raise RuntimeError(f"Slurm `sbatch` not found on cluster: {err_sb.strip()}")

        lmp = shlex.quote(config.lammps_executable.strip())
        rc_lmp, out_lmp, _ = self._ssh.exec_command(
            f"command -v {lmp} || (test -x {lmp} && echo {lmp})"
        )
        lmp_status = out_lmp.strip() if rc_lmp == 0 else f"not in PATH ({config.lammps_executable}; may need module load)"
        return f"sbatch: {out_sb.strip()} | LAMMPS: {lmp_status}"

    def submit_job(
        self,
        *,
        config: ClusterConnectionConfig,
        spec: SbatchJobSpec,
        script_text: str,
        local_files: list[Path],
        remote_subdir: str | None = None,
    ) -> SubmittedJob:
        base_dir = config.remote_output_dir.rstrip("/")
        subdir = remote_subdir or f"{spec.job_name.strip()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        remote_dir = posixpath.join(base_dir, subdir)
        self._ssh.ensure_remote_dir(remote_dir)

        script_name = f"{spec.job_name.strip()}.sbatch"
        remote_script = posixpath.join(remote_dir, script_name)
        # Normalize to LF so Linux Slurm accepts scripts edited on Windows.
        self._ssh.upload_bytes(script_text.replace("\r\n", "\n").encode("utf-8"), remote_script)

        for local_file in local_files:
            if not local_file.is_file():
                raise FileNotFoundError(f"Upload file not found: {local_file}")
            self._ssh.upload_file(local_file, posixpath.join(remote_dir, local_file.name))

        cmd = f"cd {shlex.quote(remote_dir)} && sbatch {shlex.quote(script_name)}"
        rc, out, err = self._ssh.exec_command(cmd)
        if rc != 0:
            raise RuntimeError(f"sbatch failed (rc={rc}): {err.strip() or out.strip()}")

        job_id = parse_sbatch_job_id(out)
        return SubmittedJob(job_id=job_id, remote_dir=remote_dir, script_name=script_name)

    def list_jobs(self, username: str, *, include_history: bool = False) -> list[SlurmJobRecord]:
        user = shlex.quote(username.strip())
        sq_cmd = f"squeue -u {user} -h -o '%i|%j|%T|%P|%D|%M|%l|%Z'"
        rc, out, err = self._ssh.exec_command(sq_cmd)
        if rc != 0:
            raise RuntimeError(f"squeue failed (rc={rc}): {err.strip()}")
        jobs = parse_squeue_output(out)
        seen = {j.job_id for j in jobs}

        if include_history:
            sa_cmd = (
                f"sacct -u {user} -X -n -P "
                "--format=JobID,JobName,State,Partition,NNodes,Elapsed,Timelimit,WorkDir"
            )
            rc_h, out_h, _ = self._ssh.exec_command(sa_cmd)
            if rc_h == 0:
                for rec in parse_sacct_output(out_h):
                    if rec.job_id not in seen:
                        jobs.append(rec)
                        seen.add(rec.job_id)
        return jobs

    def cancel_job(self, job_id: str) -> str:
        safe_id = validate_job_id(job_id)
        rc, out, err = self._ssh.exec_command(f"scancel {safe_id}")
        if rc != 0:
            raise RuntimeError(f"scancel {safe_id} failed: {err.strip() or out.strip()}")
        return f"Cancelled Slurm job {safe_id}."

    def inspect_job(self, job_id: str) -> str:
        safe_id = validate_job_id(job_id)
        rc, out, err = self._ssh.exec_command(f"scontrol show job {safe_id}")
        if rc != 0:
            raise RuntimeError(f"scontrol failed: {err.strip() or out.strip()}")
        return out

    def fetch_job_log(self, remote_dir: str, filename: str, *, lines: int = 2000) -> str:
        remote_file = posixpath.join(remote_dir.rstrip("/"), filename)
        cmd = f"tail -n {max(1, int(lines))} {shlex.quote(remote_file)}"
        rc, out, err = self._ssh.exec_command(cmd)
        if rc != 0:
            raise RuntimeError(f"Could not read {remote_file}: {err.strip()}")
        return out

    def download_job_file(self, remote_dir: str, filename: str, local_path: Path) -> Path:
        remote_file = posixpath.join(remote_dir.rstrip("/"), filename)
        self._ssh.download_file(remote_file, local_path)
        return local_path

    def download_job_outputs(self, remote_dir: str, local_dir: Path) -> list[Path]:
        names = self._ssh.list_remote_files(remote_dir)
        downloaded: list[Path] = []
        for name in names:
            target = local_dir / name
            self._ssh.download_file(posixpath.join(remote_dir.rstrip("/"), name), target)
            downloaded.append(target)
        return downloaded
