"""SSH/SFTP transport protocol and Paramiko implementation."""

from __future__ import annotations

import posixpath
import stat
import threading
from pathlib import Path
from typing import Protocol

import paramiko

from gui.cluster.models import ClusterConnectionConfig


class SSHClientProtocol(Protocol):
    def connect(self, config: ClusterConnectionConfig) -> None: ...
    def disconnect(self) -> None: ...
    def is_connected(self) -> bool: ...
    def exec_command(self, command: str, timeout: float = 30.0) -> tuple[int, str, str]: ...
    def ensure_remote_dir(self, remote_dir: str) -> None: ...
    def upload_bytes(self, content: bytes, remote_path: str) -> None: ...
    def upload_file(self, local_path: Path, remote_path: str) -> None: ...
    def list_remote_files(self, remote_dir: str) -> list[str]: ...
    def download_file(self, remote_path: str, local_path: Path) -> None: ...


class ParamikoSSHClient:
    """Thread-safe persistent Paramiko SSH + SFTP client."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._client: paramiko.SSHClient | None = None
        self._sftp: paramiko.SFTPClient | None = None

    def connect(self, config: ClusterConnectionConfig) -> None:
        with self._lock:
            self.disconnect()
            client = paramiko.SSHClient()
            # shortcut: AutoAddPolicy accepts unknown host keys; add known_hosts verification dialog for untrusted networks
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            kwargs: dict[str, object] = {
                "hostname": config.host.strip(),
                "port": config.port,
                "username": config.username.strip(),
                "timeout": 15.0,
                "banner_timeout": 15.0,
                "allow_agent": False,
                "look_for_keys": False,
            }
            if config.auth_mode == "password":
                kwargs["password"] = config.password
            else:
                kwargs["key_filename"] = str(config.key_path)
                if config.key_passphrase:
                    kwargs["passphrase"] = config.key_passphrase

            client.connect(**kwargs)
            transport = client.get_transport()
            if transport is not None:
                transport.set_keepalive(30)
            self._client = client
            self._sftp = client.open_sftp()

    def disconnect(self) -> None:
        with self._lock:
            if self._sftp is not None:
                try:
                    self._sftp.close()
                except Exception:
                    pass
                self._sftp = None
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None

    def is_connected(self) -> bool:
        with self._lock:
            if self._client is None:
                return False
            transport = self._client.get_transport()
            return transport is not None and transport.is_active()

    def _require_client(self) -> tuple[paramiko.SSHClient, paramiko.SFTPClient]:
        if self._client is None or self._sftp is None or not self.is_connected():
            raise RuntimeError("Not connected to SSH cluster. Connect first.")
        return self._client, self._sftp

    def _resolve_tilde(self, remote_path: str) -> str:
        if remote_path == "~" or remote_path.startswith("~/"):
            _, sftp = self._require_client()
            home = sftp.normalize(".")
            suffix = remote_path[2:] if remote_path.startswith("~/") else ""
            return posixpath.join(home, suffix) if suffix else home
        return remote_path

    def exec_command(self, command: str, timeout: float = 30.0) -> tuple[int, str, str]:
        with self._lock:
            client, _ = self._require_client()
            _, stdout, stderr = client.exec_command(command, timeout=timeout)
            rc = stdout.channel.recv_exit_status()
            out_text = stdout.read().decode("utf-8", errors="replace")
            err_text = stderr.read().decode("utf-8", errors="replace")
            return (rc, out_text, err_text)

    def ensure_remote_dir(self, remote_dir: str) -> None:
        with self._lock:
            _, sftp = self._require_client()
            resolved = self._resolve_tilde(remote_dir)
            parts = resolved.strip("/").split("/")
            current = "/" if resolved.startswith("/") else ""
            for part in parts:
                if not part:
                    continue
                current = posixpath.join(current, part) if current else part
                try:
                    sftp.stat(current)
                except FileNotFoundError:
                    sftp.mkdir(current)

    def upload_bytes(self, content: bytes, remote_path: str) -> None:
        with self._lock:
            _, sftp = self._require_client()
            resolved = self._resolve_tilde(remote_path)
            with sftp.file(resolved, "wb") as fh:
                fh.write(content)

    def upload_file(self, local_path: Path, remote_path: str) -> None:
        with self._lock:
            _, sftp = self._require_client()
            resolved = self._resolve_tilde(remote_path)
            sftp.put(str(local_path), resolved)

    def list_remote_files(self, remote_dir: str) -> list[str]:
        with self._lock:
            _, sftp = self._require_client()
            resolved = self._resolve_tilde(remote_dir)
            files: list[str] = []
            for entry in sftp.listdir_attr(resolved):
                if stat.S_ISREG(entry.st_mode or 0):
                    files.append(entry.filename)
            return sorted(files)

    def download_file(self, remote_path: str, local_path: Path) -> None:
        with self._lock:
            _, sftp = self._require_client()
            resolved = self._resolve_tilde(remote_path)
            local_path.parent.mkdir(parents=True, exist_ok=True)
            sftp.get(resolved, str(local_path))
