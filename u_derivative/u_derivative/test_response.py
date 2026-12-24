# SPDX-License-Identifier: LGPL-3.0-or-later
"""Validate the response extractor using synthetic QE records."""

import json
import unittest
from pathlib import (
    Path,
)
from tempfile import (
    TemporaryDirectory,
)

import numpy as np

from .qe_response import (
    dudarev_response,
    read_frame,
)
from .run_tests import (
    load,
)


def example() -> str:
    rows = "\n".join(" ".join(str(value) for value in row) for row in 0.5 * np.eye(5))
    return (
        "Hubbard projectors: atomic\nDudarev formulation\nU(Fe1-3d) = 3.4000\n"
        "Tr[ns(  1)] ignore initial values\nEnd of self-consistent calculation\n"
        "Tr[ns(  1)]\n"
        f"SPIN  1\noccupation matrix ns (before diag.):\n{rows}\n"
        f"SPIN  2\noccupation matrix ns (before diag.):\n{rows}\n"
        "Hubbard energy = 0.312 Ry\nconvergence has been achieved\nJOB DONE.\n"
    )


class ResponseTests(unittest.TestCase):
    def test_output_selection(self) -> None:
        """Reject duplicate frame IDs unless one output is explicitly selected."""
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "Fe" / "set.000"
            folder.mkdir(parents=True)
            arrays = {
                "coord": np.zeros((1, 3)),
                "force": np.zeros((1, 3)),
                "energy": np.zeros(1),
                "fparam": np.ones((1, 1)),
                "box": np.eye(3).reshape(1, 9),
                "uparam": np.array([[3.4]]),
            }
            for name, array in arrays.items():
                np.save(folder / name, array, allow_pickle=False)
            record = {
                "has_binding_block": True,
                "converged": True,
                "e_free_binding_ry": 0.0,
                "hubbard_energy": 0.312,
                "pressure_kbar": 0.0,
            }
            outputs = {
                "Fe/frame_0007/scf.out": record,
                "Fe/frame_0007/repeat.out": record,
            }
            index = root / "index.json"
            index.write_text(json.dumps({"outputs": outputs}), encoding="utf8")
            with self.assertRaises(ValueError):
                load(index, root)
            data = load(index, root, output_name="scf.out")
            np.testing.assert_array_equal(data["Fe"]["ids"], [7])

    def test_off_diagonal(self) -> None:
        occupation = np.zeros((2, 2, 5, 5))
        occupation[0] = np.eye(5)
        occupation[1] = 0.5 * np.eye(5)
        occupation[1, 0, 1, 2] = occupation[1, 0, 2, 1] = 0.1
        np.testing.assert_allclose(dudarev_response(occupation), [0, 1.24])
        occupation[1, 0, 2, 1] = 0
        with self.assertRaises(ValueError):
            dudarev_response(occupation)

    def test_complex_occupations(self) -> None:
        with self.assertRaises(ValueError):
            dudarev_response(np.full((2, 5, 5), 1j))

    def test_final_block_and_rejection(self) -> None:
        with TemporaryDirectory() as temp:
            path = Path(temp) / "example.out"
            path.write_text(example(), encoding="utf8")
            occupation = read_frame(path, [3.4], 0.312)
            np.testing.assert_allclose(dudarev_response(occupation), [1.25])
            with self.assertRaises(ValueError):
                read_frame(path, [3.5], 0.312)
            for text in (
                "SPIN  2",
                "End of self-consistent calculation",
                "convergence has been achieved",
                "JOB DONE",
            ):
                path.write_text(example().replace(text, ""), encoding="utf8")
                with self.assertRaises(ValueError):
                    read_frame(path, [3.4], 0.312)


if __name__ == "__main__":
    unittest.main()
