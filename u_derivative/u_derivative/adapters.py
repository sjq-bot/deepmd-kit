# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reference Jacobians for finite differences and PyTorch models."""

from __future__ import (
    annotations,
)

from abc import (
    ABC,
    abstractmethod,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from . import (
    ucorr,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from torch import (
        Tensor,
    )


class _JacobianAdapter(ABC):
    @abstractmethod
    def jacobian(self, coord: np.ndarray, box: np.ndarray) -> np.ndarray:
        """Return the site-by-atom Cartesian Jacobian."""

    def force(
        self, coord: np.ndarray, box: np.ndarray, response: np.ndarray
    ) -> np.ndarray:
        """Contract the full Jacobian, including angular contributions."""
        return -np.einsum("i,iak->ak", response, self.jacobian(coord, box))

    def pair_slopes(
        self, coord: np.ndarray, box: np.ndarray, cutoff: float | None = None
    ) -> ucorr.Slopes:
        """Project the gradient only if radial pairs reconstruct it exactly."""
        first, second, distance, rhat = ucorr.pair_geometry(coord, box, cutoff)
        jacobian = self.jacobian(coord, box)
        gi = np.einsum("pa,pa->p", jacobian[first, second], rhat)
        gj = -np.einsum("pa,pa->p", jacobian[second, first], rhat)
        reconstructed = ucorr.jacobian_from_pairs(
            len(coord), first, second, rhat, gi, gj
        )
        if not np.allclose(jacobian, reconstructed, atol=1e-7, rtol=1e-5):
            raise ValueError(
                "Radial projection loses gradients. Use the full force instead."
            )
        return first, second, distance, rhat, gi, gj


class CartesianFDUMap(_JacobianAdapter):
    """Compute the full coordinate Jacobian with six evaluations per atom."""

    def __init__(
        self,
        predict_u: Callable[[np.ndarray, np.ndarray], np.ndarray],
        step: float = 1e-4,
    ) -> None:
        if step <= 0:
            raise ValueError("The displacement step must be positive.")
        self.predict_u = predict_u
        self.step = step

    def jacobian(self, coord: np.ndarray, box: np.ndarray) -> np.ndarray:
        """Return the site-by-atom Cartesian Jacobian."""
        coord = np.asarray(coord, dtype=float)
        n_atoms = len(coord)
        jacobian = np.zeros((n_atoms, n_atoms, 3))
        for atom in range(n_atoms):
            for axis in range(3):
                plus, minus = coord.copy(), coord.copy()
                plus[atom, axis] += self.step
                minus[atom, axis] -= self.step

                up = np.asarray(self.predict_u(plus, box)).reshape(n_atoms)
                um = np.asarray(self.predict_u(minus, box)).reshape(n_atoms)
                jacobian[:, atom, axis] = (up - um) / (2 * self.step)
        return jacobian


class TorchUMap(_JacobianAdapter):
    """Differentiate a scalar-per-site PyTorch model in double precision."""

    def __init__(self, net: Callable[[Tensor, Tensor], Tensor]) -> None:
        self.net = net

    def jacobian(self, coord: np.ndarray, box: np.ndarray) -> np.ndarray:
        """Return the site-by-atom Cartesian Jacobian."""
        import torch

        positions = torch.tensor(
            np.asarray(coord, float), dtype=torch.float64, requires_grad=True
        )
        cell = torch.tensor(np.asarray(box, float), dtype=torch.float64)

        def predict(coords: Tensor) -> Tensor:
            return self.net(coords, cell).reshape(len(coords))

        jacobian = torch.autograd.functional.jacobian(predict, positions)
        return jacobian.detach().cpu().numpy()


class ShellLinearUMap(ucorr.DensityUMap):
    """Retain the previous name for the Gaussian density model."""
