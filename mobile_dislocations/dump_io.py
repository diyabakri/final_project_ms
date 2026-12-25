"""Fast LAMMPS dump file reading, annotation, and summary writing."""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Sequence

import numpy as np

from .models import CycleDislocationCount, DumpFrame, MobileDislocationResult
from .pbc import convert_positions_to_cartesian, parse_box_bounds


def _read_lines(path: Path) -> list[str]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
            return handle.readlines()
    with open(path, "rt", encoding="utf-8") as handle:
        return handle.readlines()


def _find_column_index(columns: Sequence[str], candidates: Sequence[str]) -> int:
    for name in candidates:
        if name in columns:
            return columns.index(name)
    raise ValueError(f"Missing required column(s): {', '.join(candidates)}")


def _locate_atoms_section(lines: Sequence[str]) -> tuple[int, int, list[str]]:
    atoms_idx: int | None = None
    for idx, line in enumerate(lines):
        if line.startswith("ITEM: ATOMS"):
            atoms_idx = idx
            break

    if atoms_idx is None:
        raise ValueError("Could not find ITEM: ATOMS section in dump file")

    end_idx = len(lines)
    atom_lines: list[str] = []
    for idx in range(atoms_idx + 1, len(lines)):
        line = lines[idx]
        if line.startswith("ITEM:"):
            end_idx = idx
            break
        if line.strip():
            atom_lines.append(line)

    return atoms_idx, end_idx, atom_lines


def _parse_atom_table(
    atom_lines: Sequence[str],
    n_cols: int,
    id_idx: int,
    x_idx: int,
    y_idx: int,
    z_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Parse atom IDs and 3D coordinates using C-level NumPy with text fallback."""
    n_atoms = len(atom_lines)
    if n_atoms == 0:
        return np.empty(0, dtype=np.int64), np.empty((0, 3), dtype=np.float64)

    flat = np.fromstring("".join(atom_lines), dtype=np.float64, sep=" ")
    if flat.size == n_atoms * n_cols:
        table = flat.reshape(n_atoms, n_cols)
        atom_ids = table[:, id_idx].astype(np.int64)
        coords = np.column_stack((table[:, x_idx], table[:, y_idx], table[:, z_idx]))
        return atom_ids, coords

    # Fallback when dump contains non-numeric columns (e.g. element symbols)
    atom_ids = np.empty(n_atoms, dtype=np.int64)
    coords = np.empty((n_atoms, 3), dtype=np.float64)
    for row_idx, line in enumerate(atom_lines):
        fields = line.split()
        atom_ids[row_idx] = int(fields[id_idx])
        coords[row_idx, 0] = float(fields[x_idx])
        coords[row_idx, 1] = float(fields[y_idx])
        coords[row_idx, 2] = float(fields[z_idx])
    return atom_ids, coords


def read_dump(path: Path) -> DumpFrame:
    """Read a LAMMPS dump file (.gz or plain text) and return ID-sorted positions."""
    lines = _read_lines(path)
    box = parse_box_bounds(lines)
    atoms_idx, end_idx, atom_lines = _locate_atoms_section(lines)
    columns = tuple(lines[atoms_idx].split()[2:])

    x_name = "x" if "x" in columns else "xs"
    y_name = "y" if "y" in columns else "ys"
    z_name = "z" if "z" in columns else "zs"

    id_idx = _find_column_index(columns, ("id",))
    x_idx = _find_column_index(columns, ("x", "xs"))
    y_idx = _find_column_index(columns, ("y", "ys"))
    z_idx = _find_column_index(columns, ("z", "zs"))

    atom_ids, coords = _parse_atom_table(
        atom_lines, len(columns), id_idx, x_idx, y_idx, z_idx
    )
    coords = convert_positions_to_cartesian(coords, (x_name, y_name, z_name), box)

    order = np.argsort(atom_ids, kind="mergesort")
    return DumpFrame(
        atom_ids=atom_ids[order],
        positions=coords[order],
        box=box,
        columns=columns,
        raw_lines=tuple(lines),
        atoms_header_index=atoms_idx,
        atoms_end_index=end_idx,
        atom_lines=tuple(atom_lines),
        id_column_index=id_idx,
    )


def write_annotated_dump(
    frame: DumpFrame,
    result: MobileDislocationResult,
    output_path: Path,
) -> None:
    """Write dump frame with appended group, dx, dy, dz, displacement columns."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = frame.raw_lines[frame.atoms_header_index].rstrip("\r\n")
    updated: list[str] = list(frame.raw_lines[: frame.atoms_header_index])
    updated.append(f"{header} group dx dy dz displacement\n")

    id_col = frame.id_column_index
    sorted_ids = frame.atom_ids
    groups = result.group_ids
    disps = result.displacements
    mags = result.magnitudes

    # Binary search into sorted_ids avoids building a huge Python dict for millions of atoms.
    for atom_line in frame.atom_lines:
        atom_id = int(atom_line.split()[id_col])
        idx = int(np.searchsorted(sorted_ids, atom_id))
        updated.append(
            f"{atom_line.rstrip()} {int(groups[idx])} "
            f"{disps[idx, 0]} {disps[idx, 1]} {disps[idx, 2]} {mags[idx]}\n"
        )

    updated.extend(frame.raw_lines[frame.atoms_end_index :])

    if output_path.suffix == ".gz":
        with gzip.open(output_path, "wt", encoding="utf-8") as target:
            target.writelines(updated)
        return
    with open(output_path, "wt", encoding="utf-8") as target:
        target.writelines(updated)


def write_dislocation_counts(
    output_path: Path,
    counts: Sequence[CycleDislocationCount],
) -> None:
    """Write cycle dislocation count summary CSV sorted numerically by cycle."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _sort_key(item: CycleDislocationCount) -> tuple[int, str]:
        if item.cycle.isdigit():
            return (0, f"{int(item.cycle):020d}")
        return (1, item.cycle)

    with open(output_path, "wt", encoding="utf-8") as target:
        for item in sorted(counts, key=_sort_key):
            if item.atoms_per_dislocation:
                atoms_csv = ",".join(str(v) for v in item.atoms_per_dislocation)
                target.write(f"{item.cycle},{item.dislocation_count},{atoms_csv}\n")
            else:
                target.write(f"{item.cycle},{item.dislocation_count}\n")


def infer_cycle_from_filename(path: Path) -> str:
    """Infer numeric cycle suffix from a dump filename, or return 'single'."""
    name = path.name[:-3] if path.name.endswith(".gz") else path.name
    parts = name.split(".")
    if parts and parts[-1].isdigit():
        return parts[-1]
    return "single"
