import argparse
import gzip
import numpy as np
import sys
from pathlib import Path
from typing import List, Tuple

from pbc_utils import (
    apply_minimum_image_array,
    convert_position_to_cartesian,
    parse_box_bounds_from_dump_lines,
)


COS_THETA_MAX = 0.9
D = 3  # Angstrom
N = 6
R_MAX = 5  # Angstrom
R_MIN = 0.8  # Angstrom


def find_column_index(columns: List[str], candidates: List[str]) -> int:
    for name in candidates:
        if name in columns:
            return columns.index(name)
    raise ValueError(f"Missing required column(s): {', '.join(candidates)}")


def parse_atoms_section(
    atom_lines: List[str],
    columns: List[str],
    box_lows: Tuple[float, float, float],
    box_lengths: Tuple[float, float, float],
) -> np.ndarray:
    x_name = "x" if "x" in columns else "xs"
    y_name = "y" if "y" in columns else "ys"
    z_name = "z" if "z" in columns else "zs"

    x_idx = find_column_index(columns, ["x", "xs"])
    y_idx = find_column_index(columns, ["y", "ys"])
    z_idx = find_column_index(columns, ["z", "zs"])
    id_idx = find_column_index(columns, ["id"])

    data = []
    for line in atom_lines:
        values = line.split()
        atom_id = int(values[id_idx])
        x = float(values[x_idx])
        y = float(values[y_idx])
        z = float(values[z_idx])

        # Convert scaled coordinates to Cartesian so displacement and PBC use Angstrom units.
        x, y, z = convert_position_to_cartesian(
            x,
            y,
            z,
            x_name,
            y_name,
            z_name,
            box_lows,
            box_lengths,
        )

        data.append([atom_id, x, y, z])

    arr = np.array(data)
    # Sort by atom ID
    arr = arr[arr[:, 0].argsort()]
    return arr


def compute_mobile_dislocations(
    old_positions: np.ndarray,
    new_positions: np.ndarray,
    box_lengths: Tuple[float, float, float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, List[int]]:
    """
    Identifies groups of atoms that moved together.
    Returns: group_ids, displacements, magnitudes
    """
    aa_all_locations = new_positions[:, 1:4]
    aa_all_displacements = apply_minimum_image_array(aa_all_locations - old_positions[:, 1:4], box_lengths)
    a_all_magnitudes = np.linalg.norm(aa_all_displacements, axis=1)

    a_indices = np.nonzero(np.logical_and(a_all_magnitudes > R_MIN, a_all_magnitudes < R_MAX))[0]

    print(f"Atoms with movement between {R_MIN} and {R_MAX}: {len(a_indices)}", file=sys.stderr)

    aa_locations = aa_all_locations[a_indices]
    aa_displacements = aa_all_displacements[a_indices]
    aa_normalized_displacements = aa_displacements / np.linalg.norm(aa_displacements, axis=1)[:, np.newaxis]

    group = 1
    a_group_numbers = -np.ones_like(a_indices)

    for initial_atom in range(len(a_indices)):
        if a_group_numbers[initial_atom] != -1:
            continue

        a_group_numbers[initial_atom] = 0
        a_atoms_in_group = np.array([initial_atom])
        place_in_list = 0

        while place_in_list < len(a_atoms_in_group):
            a_potential_neighbor = a_group_numbers == -1
            aa_delta = aa_locations - aa_locations[a_atoms_in_group[place_in_list]]
            aa_delta = apply_minimum_image_array(aa_delta, box_lengths)
            a_atom_is_close = (
                np.linalg.norm(aa_delta, axis=1) < D
            )
            a_atom_moved_together = (
                np.abs(
                    np.dot(aa_normalized_displacements, aa_normalized_displacements[a_atoms_in_group[place_in_list]])
                )
                > COS_THETA_MAX
            )
            a_neighbors = np.nonzero(a_potential_neighbor & a_atom_is_close & a_atom_moved_together)[0]
            if a_neighbors.size > 0:
                a_group_numbers[a_neighbors] = 0
                a_atoms_in_group = np.concatenate((a_atoms_in_group, a_neighbors))
            place_in_list += 1

        if len(a_atoms_in_group) >= N:
            a_group_numbers[a_atoms_in_group] = group
            group += 1

    a_atom_groups = -10 * np.ones_like(a_all_magnitudes)
    a_atom_groups[a_indices] = a_group_numbers

    moving_dislocation_count = group - 1
    atoms_per_dislocation: List[int] = []
    for group_id in range(1, moving_dislocation_count + 1):
        atoms_per_dislocation.append(int(np.sum(a_atom_groups == group_id)))

    return a_atom_groups, aa_all_displacements, a_all_magnitudes, moving_dislocation_count, atoms_per_dislocation


def process_dump(
    old_dump_path: Path,
    new_dump_path: Path,
    output_path: Path,
) -> Tuple[int, List[int]]:
    """
    Compare two dump files and add group, dx, dy, dz, displacement columns.
    Writes output to output_path. If output_path == new_dump_path, modifies in-place.
    """
    def read_file(path: Path) -> List[str]:
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
                return f.readlines()
        else:
            with open(path, "rt", encoding="utf-8") as f:
                return f.readlines()

    def read_atoms_section_from_lines(lines: List[str]) -> Tuple[List[str], List[str]]:
        atom_lines = []
        header_lines = []
        in_atoms = False

        for i, line in enumerate(lines):
            if line.startswith("ITEM: ATOMS"):
                header_lines = lines[:i+1]
                in_atoms = True
                continue

            if in_atoms:
                if line.startswith("ITEM:"):
                    break
                if line.strip():
                    atom_lines.append(line)

        return header_lines, atom_lines

    # Read both files into memory
    old_lines = read_file(old_dump_path)
    new_lines = read_file(new_dump_path)

    old_headers, old_atoms = read_atoms_section_from_lines(old_lines)
    new_headers, new_atoms = read_atoms_section_from_lines(new_lines)

    if not old_headers or not new_headers:
        raise ValueError("Could not find ATOMS section in one or both dump files")

    old_columns = old_headers[-1].split()[2:]
    new_columns = new_headers[-1].split()[2:]

    old_box_lows, old_box_lengths = parse_box_bounds_from_dump_lines(old_lines)
    new_box_lows, new_box_lengths = parse_box_bounds_from_dump_lines(new_lines)
    old_positions = parse_atoms_section(old_atoms, old_columns, old_box_lows, old_box_lengths)
    new_positions = parse_atoms_section(new_atoms, new_columns, new_box_lows, new_box_lengths)

    old_ids = old_positions[:, 0].astype(np.int64)
    new_ids = new_positions[:, 0].astype(np.int64)
    if old_ids.shape != new_ids.shape or not np.array_equal(old_ids, new_ids):
        raise ValueError("Atom IDs differ between old and new dumps; cannot compute one-to-one displacement")

    if not np.allclose(np.array(old_box_lengths), np.array(new_box_lengths), rtol=1e-10, atol=1e-12):
        print(
            "Warning: old/new box lengths differ; using final-frame box lengths for PBC displacement.",
            file=sys.stderr,
        )

    group_ids, displacements, magnitudes, moving_dislocation_count, atoms_per_dislocation = compute_mobile_dislocations(
        old_positions,
        new_positions,
        new_box_lengths,
    )

    id_to_index = {int(atom_id): idx for idx, atom_id in enumerate(new_ids)}
    new_id_idx = find_column_index(new_columns, ["id"])

    # Find the ATOMS section in new_lines and reconstruct with added columns
    atoms_idx = None
    for i, line in enumerate(new_lines):
        if line.startswith("ITEM: ATOMS"):
            atoms_idx = i
            break

    if atoms_idx is None:
        raise ValueError("Could not find ATOMS section in new dump")

    # Find the end of ATOMS section (next ITEM: line or end of file)
    atoms_end_idx = len(new_lines)
    for i in range(atoms_idx + 1, len(new_lines)):
        if new_lines[i].startswith("ITEM:"):
            atoms_end_idx = i
            break

    # Reconstruct the file with updated ATOMS header and data
    new_header = new_headers[-1].rstrip("\n")
    updated_lines = (
        new_lines[:atoms_idx]
        + [f"{new_header} group dx dy dz displacement\n"]
    )

    for atom_line in new_atoms:
        fields = atom_line.split()
        atom_id = int(fields[new_id_idx])
        atom_idx = id_to_index[atom_id]

        group_val = int(group_ids[atom_idx])
        dx = displacements[atom_idx, 0]
        dy = displacements[atom_idx, 1]
        dz = displacements[atom_idx, 2]
        disp = magnitudes[atom_idx]
        updated_lines.append(f"{atom_line.rstrip()} {group_val} {dx} {dy} {dz} {disp}\n")

    updated_lines.extend(new_lines[atoms_end_idx:])

    # Write output
    if output_path.suffix == ".gz":
        with gzip.open(output_path, "wt", encoding="utf-8") as target:
            target.writelines(updated_lines)
    else:
        with open(output_path, "wt", encoding="utf-8") as target:
            target.writelines(updated_lines)

    return moving_dislocation_count, atoms_per_dislocation


def write_moving_dislocation_counts(output_path: Path, counts: List[Tuple[str, int, List[int]]]) -> None:

    def sort_key(item: Tuple[str, int, List[int]]) -> Tuple[int, str]:
        cycle = item[0]
        if cycle.isdigit():
            return (0, f"{int(cycle):020d}")
        return (1, cycle)

    with open(output_path, "wt", encoding="utf-8") as target:
        for cycle, count, atoms_per_dislocation in sorted(counts, key=sort_key):
            if atoms_per_dislocation:
                atoms_csv = ",".join(str(value) for value in atoms_per_dislocation)
                target.write(f"{cycle},{count},{atoms_csv}\n")
            else:
                target.write(f"{cycle},{count}\n")


def infer_cycle_from_filename(path: Path) -> str:
    name = path.name
    if name.endswith(".gz"):
        name = name[:-3]
    parts = name.split(".")
    if parts and parts[-1].isdigit():
        return parts[-1]
    return "single"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Either scan a folder for stp.dmp.d.processed.* / stp.dmp.processed.* pairs, "
            "or compare one explicit initial/final dump-file pair. Adds columns: "
            "group, dx, dy, dz, displacement."
        )
    )
    parser.add_argument(
        "folder",
        nargs="?",
        type=Path,
        help="Path to folder containing stp.dmp.d.processed.* and stp.dmp.processed.* files",
    )
    parser.add_argument(
        "--initial-file",
        type=Path,
        help="Initial/reference dump file (old positions) for single-file comparison mode",
    )
    parser.add_argument(
        "--final-file",
        type=Path,
        help="Final dump file (new positions) for single-file comparison mode",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        help="Output dump file for single-file comparison mode",
    )
    parser.add_argument(
        "--scan-gz-raw",
        action="store_true",
        help=(
            "Folder mode: scan stp.dmp.d.*.gz and matching stp.dmp.*.gz files, "
            "writing plain-text outputs named stp.dmp.group.*"
        ),
    )
    args = parser.parse_args()

    single_mode_args = [args.initial_file, args.final_file, args.output_file]
    if any(value is not None for value in single_mode_args):
        if not all(value is not None for value in single_mode_args):
            parser.error("Single-file mode requires --initial-file, --final-file, and --output-file")

        if not args.initial_file.exists():
            raise FileNotFoundError(f"Initial file not found: {args.initial_file}")
        if not args.final_file.exists():
            raise FileNotFoundError(f"Final file not found: {args.final_file}")

        print(f"Processing {args.final_file.name} against {args.initial_file.name}...", file=sys.stderr)
        moving_count, atoms_per_dislocation = process_dump(args.initial_file, args.final_file, args.output_file)
        cycle = infer_cycle_from_filename(args.final_file)
        counts_path = args.output_file.parent / "moving_dislocations_count.txt"
        write_moving_dislocation_counts(counts_path, [(cycle, moving_count, atoms_per_dislocation)])
        print(f"Wrote output to {args.output_file}")
        print(f"Wrote output to {counts_path}")
        return

    if args.folder is None:
        parser.error("Provide a folder or use --initial-file, --final-file, and --output-file")

    folder = args.folder
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")

    if args.scan_gz_raw:
        # Scan stp.dmp.d.<NUMBER>.gz and compare with stp.dmp.<NUMBER>.gz
        d_files = sorted(folder.glob("stp.dmp.d.*.gz"))
        if not d_files:
            print("No stp.dmp.d.*.gz files found in folder", file=sys.stderr)
            return

        counts: List[Tuple[str, int, List[int]]] = []

        for d_path in d_files:
            name = d_path.name
            if not name.endswith(".gz"):
                continue

            base_name = name[:-3]
            prefix = "stp.dmp.d."
            if not base_name.startswith(prefix):
                continue

            frame_num = base_name[len(prefix):]
            if not frame_num:
                continue

            final_path = folder / f"stp.dmp.{frame_num}.gz"
            if not final_path.exists():
                print(f"Warning: no matching stp.dmp.{frame_num}.gz for {d_path}", file=sys.stderr)
                continue

            output_path = folder / f"stp.dmp.group.{frame_num}"
            print(f"Processing {final_path.name}...", file=sys.stderr)
            moving_count, atoms_per_dislocation = process_dump(d_path, final_path, output_path)
            counts.append((frame_num, moving_count, atoms_per_dislocation))
            print(f"Wrote output to {output_path}")

        counts_path = folder / "moving_dislocations_count.txt"
        write_moving_dislocation_counts(counts_path, counts)
        print(f"Wrote output to {counts_path}")
        return

    # Default folder mode: scan stp.dmp.d.processed.* and update matching stp.dmp.processed.* in-place.
    d_processed_files = sorted(folder.glob("stp.dmp.d.processed.*"))
    if not d_processed_files:
        print("No stp.dmp.d.processed.* files found in folder", file=sys.stderr)
        return

    counts: List[Tuple[str, int, List[int]]] = []

    for d_processed_path in d_processed_files:
        # Extract the frame number from stp.dmp.d.processed.<NUMBER>
        # Handle both compressed and uncompressed
        name = d_processed_path.name
        if name.endswith(".gz"):
            base_name = name[:-3]
        else:
            base_name = name

        # Extract the number after the last dot
        parts = base_name.split(".")
        if len(parts) < 3:
            continue
        frame_num = parts[-1]

        # Find corresponding stp.dmp.processed.<NUMBER> file
        processed_path = folder / f"stp.dmp.processed.{frame_num}"
        if not processed_path.exists():
            # Try with .gz
            processed_path = folder / f"stp.dmp.processed.{frame_num}.gz"
            if not processed_path.exists():
                print(f"Warning: no matching stp.dmp.processed.{frame_num}* for {d_processed_path}", file=sys.stderr)
                continue

        if not d_processed_path.exists():
            print(f"Warning: reference file not found: {d_processed_path}", file=sys.stderr)
            continue

        # Process in-place: modify processed_path by comparing with d_processed_path
        print(f"Processing {processed_path.name}...", file=sys.stderr)
        moving_count, atoms_per_dislocation = process_dump(d_processed_path, processed_path, processed_path)
        counts.append((frame_num, moving_count, atoms_per_dislocation))
        print(f"Updated {processed_path}")

    counts_path = folder / "moving_dislocations_count.txt"
    write_moving_dislocation_counts(counts_path, counts)
    print(f"Wrote output to {counts_path}")


if __name__ == "__main__":
    main()
    
