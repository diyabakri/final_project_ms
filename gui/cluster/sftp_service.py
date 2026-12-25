"""SFTP file and directory operations over an injected SSHClientProtocol."""

from __future__ import annotations

import posixpath
from collections.abc import Callable
from pathlib import Path

from gui.cluster.models import RemoteEntry
from gui.cluster.ssh_client import SSHClientProtocol
from gui.models import ValidationError

TransferProgressCallback = Callable[[int, int, str], None]


class SftpService:
    """High-level SFTP browsing, upload, download, and directory creation."""

    def __init__(self, ssh: SSHClientProtocol) -> None:
        self._ssh = ssh

    def is_connected(self) -> bool:
        return self._ssh.is_connected()

    def list_dir(self, remote_dir: str = "~") -> tuple[str, list[RemoteEntry]]:
        return self._ssh.list_remote_dir(remote_dir)

    def make_dir(self, parent_dir: str, folder_name: str) -> str:
        cleaned = folder_name.strip()
        if not cleaned or "/" in cleaned or "\\" in cleaned or cleaned in (".", ".."):
            raise ValidationError(f"Invalid folder name: {folder_name!r}")
        target = posixpath.join(parent_dir.rstrip("/") or "/", cleaned)
        self._ssh.ensure_remote_dir(target)
        return target

    def upload_files(
        self,
        local_files: list[Path],
        remote_dir: str,
        progress_cb: TransferProgressCallback | None = None,
    ) -> list[str]:
        for local_file in local_files:
            if not local_file.is_file():
                raise FileNotFoundError(f"Upload file not found: {local_file}")

        base = remote_dir.rstrip("/") or "/"
        sizes = [f.stat().st_size for f in local_files]
        total_bytes = sum(sizes)
        done_bytes = 0
        uploaded: list[str] = []

        for local_file, fsize in zip(local_files, sizes):
            remote_path = posixpath.join(base, local_file.name)
            if progress_cb is not None:
                progress_cb(done_bytes, total_bytes, local_file.name)

            def _file_cb(
                transferred: int,
                _ftotal: int,
                *,
                offset: int = done_bytes,
                name: str = local_file.name,
            ) -> None:
                if progress_cb is not None:
                    progress_cb(min(offset + transferred, total_bytes), total_bytes, name)

            self._ssh.upload_file(
                local_file,
                remote_path,
                progress_cb=_file_cb if progress_cb is not None else None,
            )
            done_bytes += fsize
            uploaded.append(remote_path)

        if progress_cb is not None and local_files:
            progress_cb(total_bytes, total_bytes, local_files[-1].name)
        return uploaded

    def download_file(
        self,
        remote_path: str,
        local_path: Path,
        progress_cb: TransferProgressCallback | None = None,
    ) -> Path:
        name = posixpath.basename(remote_path.rstrip("/")) or remote_path
        last_total = 0

        def _file_cb(transferred: int, total: int) -> None:
            nonlocal last_total
            last_total = total
            if progress_cb is not None:
                progress_cb(transferred, total, name)

        self._ssh.download_file(
            remote_path,
            local_path,
            progress_cb=_file_cb if progress_cb is not None else None,
        )
        if progress_cb is not None:
            final_size = last_total or (local_path.stat().st_size if local_path.is_file() else 0)
            progress_cb(final_size, final_size, name)
        return local_path

    def _collect_remote_files(self, remote_dir: str, rel_prefix: Path) -> list[tuple[RemoteEntry, Path]]:
        _, entries = self._ssh.list_remote_dir(remote_dir)
        files: list[tuple[RemoteEntry, Path]] = []
        for entry in entries:
            rel = rel_prefix / entry.name
            if entry.is_dir:
                files.extend(self._collect_remote_files(entry.path, rel))
            else:
                files.append((entry, rel))
        return files

    def download_dir(
        self,
        remote_dir: str,
        local_dir: Path,
        progress_cb: TransferProgressCallback | None = None,
    ) -> list[Path]:
        local_dir.mkdir(parents=True, exist_ok=True)
        items = self._collect_remote_files(remote_dir, Path("."))
        total_bytes = sum(entry.size for entry, _ in items)
        done_bytes = 0
        saved: list[Path] = []

        for entry, rel in items:
            target = local_dir / rel
            if progress_cb is not None:
                progress_cb(done_bytes, total_bytes, entry.name)

            def _file_cb(
                transferred: int,
                _ftotal: int,
                *,
                offset: int = done_bytes,
                name: str = entry.name,
            ) -> None:
                if progress_cb is not None:
                    progress_cb(min(offset + transferred, total_bytes), total_bytes, name)

            self._ssh.download_file(
                entry.path,
                target,
                progress_cb=_file_cb if progress_cb is not None else None,
            )
            done_bytes += entry.size
            saved.append(target)

        if progress_cb is not None and items:
            progress_cb(total_bytes, total_bytes, items[-1][0].name)
        return saved
