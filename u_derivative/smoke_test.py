# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check force and virial contractions on a synthetic periodic structure."""

import unittest

import numpy as np

from . import (
    ucorr,
)
from .adapters import (
    CartesianFDUMap,
)


class TestCorrections(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = np.array(
            [[0.1, 0.2, 0.3], [2.4, 1.1, 0.7], [0.5, 2.1, 1.7], [2.7, 2.5, 2.4]]
        )
        self.box = np.eye(3) * 6.4
        self.response = np.array([0.5, 0.6, 0.55, 0.71])
        self.model = ucorr.DensityUMap(sigmas=(1.2, 2.0), rcut=None).fit(
            [{"R": self.coord, "box": self.box, "U": np.array([3.2, 3.3, 3.45, 3.6])}]
        )

    def test_contractions(self) -> None:
        first, second, distance, direction, left, right = self.model.pair_slopes(
            self.coord, self.box
        )
        args = first, second, direction, left, right
        force = ucorr.force_correction(len(self.coord), self.response, *args)
        jacobian = ucorr.jacobian_from_pairs(len(self.coord), *args)
        direct = -np.einsum("i,iax->ax", self.response, jacobian)
        np.testing.assert_allclose(force, direct, atol=1e-12)
        numeric = CartesianFDUMap(self.model.predict, step=1e-5)
        np.testing.assert_allclose(
            numeric.jacobian(self.coord, self.box), jacobian, atol=1e-9
        )
        self.assertLess(ucorr.check_translation(force), 1e-12)
        pair_args = first, second, distance, direction, left, right, self.response
        virial = ucorr.virial_correction(*pair_args)
        volume = abs(np.linalg.det(self.box))
        stress = ucorr.stress_correction(*pair_args, volume)
        np.testing.assert_allclose(stress, -virial / volume, atol=1e-12)

    def test_derivatives(self) -> None:
        args = self.coord, self.box, self.response, self.model
        self.assertLess(ucorr.finite_difference_check(*args)[0], 1e-6)
        self.assertLess(ucorr.strain_fd_check(*args)[0], 1e-6)
        self.assertLess(ucorr.rotate_check(*args), 1e-10)

    def test_degenerate_pair(self) -> None:
        with self.assertRaises(ValueError):
            ucorr.pair_geometry(np.zeros((2, 3)), self.box)


if __name__ == "__main__":
    unittest.main()
