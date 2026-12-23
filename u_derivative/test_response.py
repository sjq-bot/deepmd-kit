"""可在干净的 GitHub 检出中运行，不依赖私有 Fe 数据。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .qe_response import dudarev_response, read_frame


def example():
    rows = "\n".join(" ".join(map(str, row)) for row in 0.5*np.eye(5))
    return (
        "Hubbard projectors: atomic\nDudarev formulation\nU(Fe1-3d) = 3.4000\n"
        "Tr[ns(  1)] initial values must be ignored\nEnd of self-consistent calculation\n"
        "Tr[ns(  1)]\n"
        f"SPIN  1\noccupation matrix ns (before diag.):\n{rows}\n"
        f"SPIN  2\noccupation matrix ns (before diag.):\n{rows}\n"
        "Hubbard energy = 0.312 Ry\nconvergence has been achieved\nJOB DONE.\n"
    )


class ResponseTests(unittest.TestCase):
    def test_off_diagonal(self):
        n = np.full((2, 2, 5, 5), 0.0)
        n[0] = np.eye(5)
        n[1] = 0.5*np.eye(5)
        n[1, 0, 1, 2] = n[1, 0, 2, 1] = 0.1
        np.testing.assert_allclose(dudarev_response(n), [0, 1.24])
        n[1, 0, 2, 1] = 0
        with self.assertRaises(ValueError):
            dudarev_response(n)

    def test_final_block_and_rejection(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "example.out"
            path.write_text(example(), encoding="utf8")
            n = read_frame(path, [3.4], 0.312)
            np.testing.assert_allclose(dudarev_response(n), [1.25])
            with self.assertRaises(ValueError):
                read_frame(path, [3.5], 0.312)
            for text in ("SPIN  2", "End of self-consistent calculation",
                         "convergence has been achieved", "JOB DONE"):
                path.write_text(example().replace(text, ""), encoding="utf8")
                with self.assertRaises(ValueError):
                    read_frame(path, [3.4], 0.312)


if __name__ == "__main__":
    unittest.main()
