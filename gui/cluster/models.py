"""Pure-Python domain models, validation, SBatch rendering, and Slurm parsers."""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

from gui.models import ValidationError

DEFAULT_PROFILE_PATH = Path.home() / ".atom_pipeline_cluster.json"

_SAFE_JOB_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SAFE_JOB_ID_RE = re.compile(r"^[0-9]+(_[0-9]+)?$")
_SBATCH_ID_RE = re.compile(r"Submitted batch job\s+(\d+)")
_VALID_LAUNCHERS = ("srun", "mpirun", "direct")


@dataclass(frozen=True, slots=True)
class ClusterConnectionConfig:
    host: str = ""
    port: int = 22
    username: str = ""
    auth_mode: str = "password"  # "password" | "keypair"
    password: str = ""
    key_path: Path = Path("")
    key_passphrase: str = ""
    lammps_executable: str = "/home/bakridi/cuda_dev/build_gpu_2/lmp"
    remote_output_dir: str = "/home/bakridi/cuda_dev"
    local_output_dir: Path = Path("output/cluster")


@dataclass(frozen=True, slots=True)
class SbatchJobSpec:
    job_name: str = "grain_relax"
    partition: str = ""
    account: str = ""
    nodes: int = 1
    ntasks_per_node: int = 8
    cpus_per_task: int = 1
    gres: str = "gpu:8"
    gpus_per_node: int = 8
    walltime: str = "04:00:00"
    memory: str = ""
    launcher: str = "mpirun"  # "srun" | "mpirun" | "direct"
    launcher_args: str = (
        "--mca mtl ^ofi --mca btl self,vader,tcp --display-allocation "
        "--map-by core:OVERSUBSCRIBE --bind-to core:overload-allowed"
    )
    lammps_executable: str = "/home/bakridi/cuda_dev/build_gpu_2/lmp"
    input_filename: str = "/home/bakridi/cuda_dev/in.re"
    stdout_pattern: str = "relax.%j.out"
    stderr_pattern: str = ""
    pre_commands: str = "module load anaconda\nsource activate cuda"
    extra_lammps_args: str = "-sf gpu -pk gpu 8"


@dataclass(frozen=True, slots=True)
class SlurmJobRecord:
    job_id: str
    name: str
    state: str
    partition: str
    nodes: str
    elapsed: str
    time_limit: str
    work_dir: str


@dataclass(frozen=True, slots=True)
class SubmittedJob:
    job_id: str
    remote_dir: str
    script_name: str


@dataclass(frozen=True, slots=True)
class RemoteEntry:
    name: str
    path: str
    is_dir: bool
    size: int = 0
    mtime: int = 0


def format_file_size(size: int) -> str:
    value = float(max(0, size))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{int(value)} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{int(size)} B"


def validate_connection_config(config: ClusterConnectionConfig) -> None:
    if not config.host.strip():
        raise ValidationError("Cluster host / IP is required.")
    if not (1 <= config.port <= 65535):
        raise ValidationError("SSH port must be between 1 and 65535.")
    if not config.username.strip():
        raise ValidationError("SSH username is required.")
    if not config.lammps_executable.strip():
        raise ValidationError("Remote LAMMPS executable path is required.")
    if not config.remote_output_dir.strip():
        raise ValidationError("Remote output directory is required.")

    if config.auth_mode == "password":
        if not config.password:
            raise ValidationError("Password is required when using password authentication.")
        return

    if config.auth_mode == "keypair":
        if not str(config.key_path).strip() or not config.key_path.is_file():
            raise ValidationError(f"SSH private key file does not exist: {config.key_path}")
        return

    raise ValidationError(f"Unsupported authentication mode: {config.auth_mode}")


def validate_job_id(job_id: str) -> str:
    cleaned = job_id.strip()
    if not _SAFE_JOB_ID_RE.match(cleaned):
        raise ValidationError(f"Invalid Slurm job ID: {job_id!r}")
    return cleaned


def render_sbatch_script(spec: SbatchJobSpec) -> str:
    job_name = spec.job_name.strip()
    if not job_name or not _SAFE_JOB_NAME_RE.match(job_name):
        raise ValidationError("Job name must use only letters, digits, '.', '_', or '-'.")
    if spec.nodes < 1:
        raise ValidationError("Nodes must be at least 1.")
    if spec.ntasks_per_node < 1:
        raise ValidationError("Tasks per node must be at least 1.")
    if spec.cpus_per_task < 1:
        raise ValidationError("CPUs per task must be at least 1.")
    if spec.gpus_per_node < 0:
        raise ValidationError("GPUs per node cannot be negative.")
    if not spec.walltime.strip():
        raise ValidationError("Walltime is required (e.g. 02:00:00).")
    if spec.launcher not in _VALID_LAUNCHERS:
        raise ValidationError(f"Unsupported launcher: {spec.launcher}")
    if not spec.lammps_executable.strip():
        raise ValidationError("LAMMPS executable is required.")
    if not spec.input_filename.strip():
        raise ValidationError("LAMMPS input script filename is required.")

    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job_name}",
    ]
    if spec.partition.strip():
        lines.append(f"#SBATCH --partition={spec.partition.strip()}")
    if spec.account.strip():
        lines.append(f"#SBATCH --account={spec.account.strip()}")
    lines.extend(
        [
            f"#SBATCH --nodes={spec.nodes}",
            f"#SBATCH --ntasks-per-node={spec.ntasks_per_node}",
            f"#SBATCH --cpus-per-task={spec.cpus_per_task}",
        ]
    )
    if spec.gres.strip():
        lines.append(f"#SBATCH --gres={spec.gres.strip()}")
    if spec.gpus_per_node > 0:
        lines.append(f"#SBATCH --gpus-per-node={spec.gpus_per_node}")
    lines.append(f"#SBATCH --time={spec.walltime.strip()}")
    if spec.memory.strip():
        lines.append(f"#SBATCH --mem={spec.memory.strip()}")
    if spec.stdout_pattern.strip():
        lines.append(f"#SBATCH --output={spec.stdout_pattern.strip()}")
    if spec.stderr_pattern.strip():
        lines.append(f"#SBATCH --error={spec.stderr_pattern.strip()}")

    pre = spec.pre_commands.strip()
    if pre:
        lines.extend(["", pre])

    lines.extend(
        [
            "",
            f"export LAMMPS_EXE={shlex.quote(spec.lammps_executable.strip())}",
            f"export IN_FILE={shlex.quote(spec.input_filename.strip())}",
            "",
            f"export OMP_NUM_THREADS=${{SLURM_CPUS_PER_TASK:-{spec.cpus_per_task}}}",
        ]
    )

    extra = spec.extra_lammps_args.strip()
    lmp_flags = f"{extra} -in \"$IN_FILE\"" if extra else "-in \"$IN_FILE\""
    l_args = spec.launcher_args.strip()

    if spec.launcher == "srun":
        prefix = f"srun {l_args}".strip()
        run_line = f"{prefix} \"$LAMMPS_EXE\" {lmp_flags}"
    elif spec.launcher == "mpirun":
        total_tasks = spec.nodes * spec.ntasks_per_node
        prefix = f"mpirun {l_args}".strip()
        run_line = f"{prefix} -np \"${{SLURM_NTASKS:-{total_tasks}}}\" -- \"$LAMMPS_EXE\" {lmp_flags}"
    else:
        run_line = f"\"$LAMMPS_EXE\" {lmp_flags}"

    lines.extend(["", run_line, ""])
    return "\n".join(lines)


def parse_sbatch_job_id(stdout: str) -> str:
    match = _SBATCH_ID_RE.search(stdout)
    if not match:
        raise ValidationError(f"Could not parse job ID from sbatch output: {stdout.strip()!r}")
    return match.group(1)


def _parse_pipe_rows(stdout: str, *, skip_substeps: bool) -> list[SlurmJobRecord]:
    records: list[SlurmJobRecord] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("|")
        if len(parts) < 8:
            continue
        job_id = parts[0].strip()
        if skip_substeps and "." in job_id:
            continue
        records.append(
            SlurmJobRecord(
                job_id=job_id,
                name=parts[1].strip(),
                state=parts[2].strip(),
                partition=parts[3].strip(),
                nodes=parts[4].strip(),
                elapsed=parts[5].strip(),
                time_limit=parts[6].strip(),
                work_dir=parts[7].strip(),
            )
        )
    return records


def parse_squeue_output(stdout: str) -> list[SlurmJobRecord]:
    return _parse_pipe_rows(stdout, skip_substeps=False)


def parse_sacct_output(stdout: str) -> list[SlurmJobRecord]:
    return _parse_pipe_rows(stdout, skip_substeps=True)


def save_cluster_profile(
    config: ClusterConnectionConfig,
    path: Path = DEFAULT_PROFILE_PATH,
) -> None:
    """Persist non-secret connection settings only (never password or passphrase)."""
    payload = {
        "host": config.host,
        "port": config.port,
        "username": config.username,
        "auth_mode": config.auth_mode,
        "key_path": str(config.key_path) if str(config.key_path) != "." else "",
        "lammps_executable": config.lammps_executable,
        "remote_output_dir": config.remote_output_dir,
        "local_output_dir": str(config.local_output_dir),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_cluster_profile(path: Path = DEFAULT_PROFILE_PATH) -> ClusterConnectionConfig:
    if not path.is_file():
        return ClusterConnectionConfig()
    data = json.loads(path.read_text(encoding="utf-8"))
    key_str = str(data.get("key_path", "")).strip()
    return ClusterConnectionConfig(
        host=str(data.get("host", "")),
        port=int(data.get("port", 22)),
        username=str(data.get("username", "")),
        auth_mode=str(data.get("auth_mode", "password")),
        password="",
        key_path=Path(key_str) if key_str else Path(""),
        key_passphrase="",
        lammps_executable=str(
            data.get("lammps_executable", "/home/bakridi/cuda_dev/build_gpu_2/lmp")
        ),
        remote_output_dir=str(data.get("remote_output_dir", "/home/bakridi/cuda_dev")),
        local_output_dir=Path(str(data.get("local_output_dir", "output/cluster"))),
    )
