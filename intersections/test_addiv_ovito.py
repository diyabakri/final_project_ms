"""Unit test for OVITO-marked dump output in intersections.addiv."""

from pathlib import Path
import numpy as np

from intersections import addiv, frame as fr


def test_write_ovito_marked_dump_marks_inserted_atoms_without_mutating_frame(tmp_path: Path) -> None:
    fr.iframetime = 100
    fr.natoms = 4
    fr.boxb = np.array([[0.0, 10.0], [0.0, 10.0], [0.0, 10.0]], dtype=np.float32)
    fr.tilt_vec = np.zeros(3, dtype=np.float32)
    fr.xp = np.array(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [2.0, 3.0, 4.0]],
        dtype=np.float32,
    )
    fr.atomtype = np.array([1, 1, 1, 1], dtype=np.int32)
    addiv.naddi = 1

    out = tmp_path / "addiv_ovito.dump"
    addiv._write_ovito_marked_dump(str(out), np.array([1, 3], dtype=np.int32), ndef_need=2)

    lines = out.read_text(encoding="utf-8").splitlines()
    assert "ITEM: ATOMS type id x y z is_inserted" in lines
    atom_rows = lines[lines.index("ITEM: ATOMS type id x y z is_inserted") + 1 :]
    assert len(atom_rows) == 4

    # atom id 1 (idx 0): bulk -> type 1, flag 0
    assert atom_rows[0].split()[0] == "1" and atom_rows[0].split()[-1] == "0"
    # atom id 2 (idx 1): interstitial -> type 2, flag 1
    assert atom_rows[1].split()[0] == "2" and atom_rows[1].split()[-1] == "1"
    # atom id 3 (idx 2): bulk -> type 1, flag 0
    assert atom_rows[2].split()[0] == "1" and atom_rows[2].split()[-1] == "0"
    # atom id 4 (idx 3): relocated vacancy atom -> type 3, flag 2
    assert atom_rows[3].split()[0] == "3" and atom_rows[3].split()[-1] == "2"

    # Original frame atom types remain unchanged for LAMMPS addiv.dat
    assert np.all(fr.atomtype == 1)
