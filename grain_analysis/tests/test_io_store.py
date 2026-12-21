"""Unit tests for checkpoint state persistence."""

import tempfile
import unittest
from pathlib import Path
import numpy as np

from grain_analysis.dislocations import DislocationState
from grain_analysis.grains import GrainHistory
from grain_analysis.io_store import CheckpointState, StateStore


class TestStateStore(unittest.TestCase):
    def test_roundtrip_checkpoint_preserves_arrays(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(Path(tmp))
            state = CheckpointState(
                grain_history=GrainHistory(
                    grain_ids=np.array([2, 3], dtype=np.int64),
                    centers=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
                    atom_counts=np.array([1000, 2000], dtype=np.int64),
                ),
                max_original_grain_id=3,
                dislocation_state=DislocationState(
                    particle_ids=np.array([1, 2, 3], dtype=np.int64),
                    cumulative_counts=np.array([0, 2, 1], dtype=np.int64),
                ),
                gb_signatures=np.array([[1, 1, 2]], dtype=np.int8),
                tj_signatures=np.empty((0, 3), dtype=np.int8),
                marker_ids={"bx": np.array([1, 3], dtype=np.int64)},
            )

            store.save(state)
            loaded = store.load()

            np.testing.assert_array_equal(loaded.grain_history.grain_ids, state.grain_history.grain_ids)
            np.testing.assert_allclose(loaded.grain_history.centers, state.grain_history.centers)
            self.assertEqual(loaded.max_original_grain_id, 3)
            np.testing.assert_array_equal(
                loaded.dislocation_state.cumulative_counts,
                state.dislocation_state.cumulative_counts,
            )
            np.testing.assert_array_equal(loaded.gb_signatures, state.gb_signatures)
            np.testing.assert_array_equal(loaded.marker_ids["bx"], state.marker_ids["bx"])


if __name__ == "__main__":
    unittest.main()
