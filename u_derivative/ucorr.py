# SPDX-License-Identifier: LGPL-3.0-or-later
"""NumPy reference for radial Hubbard U models in eV and angstroms."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import numpy as np

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Sequence,
    )

    from numpy.typing import (
        ArrayLike,
    )

FourArrays = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
Slopes = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]

RY_TO_EV = 13.605693122994


def minimum_image_vectors(coord: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Wrap pair displacements in fractional coordinates for orthogonal cells."""
    coord = np.asarray(coord, float)
    box = np.asarray(box, float)
    displacement = coord[None, :, :] - coord[:, None, :]

    images = np.round(displacement @ np.linalg.inv(box))
    return displacement - images @ box


def pair_geometry(
    coord: np.ndarray, box: np.ndarray, cutoff: float | None = None
) -> FourArrays:
    """Return unique pair indices, distances and unit vectors from i to j."""
    displacement = minimum_image_vectors(coord, box)
    first, second = np.triu_indices(len(displacement), k=1)
    vec = displacement[first, second]
    distance = np.linalg.norm(vec, axis=1)
    if cutoff is not None:
        keep = distance < cutoff
        first, second, vec, distance = (
            first[keep],
            second[keep],
            vec[keep],
            distance[keep],
        )
    if np.any(distance == 0):
        raise ValueError("Pair directions require distinct atomic positions.")
    return first, second, distance, vec / distance[:, None]


def hubbard_slope(
    ehub_ry: float, u_ev: ArrayLike, per_atom: ArrayLike | None = None
) -> np.ndarray:
    """Return site responses or estimate a single U-weighted mean per frame."""
    uparam = np.asarray(u_ev, float)
    if per_atom is not None:
        site_values = np.asarray(per_atom, float)
        if site_values.shape != uparam.shape:
            raise ValueError("Site responses and U must have matching shapes.")
        return site_values
    if np.isclose(uparam.sum(), 0):
        raise ValueError("Cannot infer a mean response when the sum of U is zero.")

    # The Hubbard energy constrains only the weighted sum of site responses.
    return np.full_like(uparam, ehub_ry * RY_TO_EV / uparam.sum())


class DensityUMap:
    """Fit atomic U to a linear combination of Gaussian neighbor densities."""

    def __init__(
        self,
        sigmas: Sequence[float] = (1.2, 1.6, 2.0, 2.5, 3.0, 3.5),
        rcut: float | None = 4.0,
        ridge: float = 1e-8,
        fixed_effects: bool = True,
    ) -> None:
        self.sigmas = tuple(float(width) for width in sigmas)
        self.rcut = rcut
        self.ridge = ridge
        self.fixed_effects = fixed_effects
        self.coef_: np.ndarray | None = None
        self.intercept_ = 0.0

    def featurize(self, coord: np.ndarray, box: np.ndarray) -> np.ndarray:
        """Accumulate Gaussian neighbor weights at both ends of each pair."""
        first, second, distance, _ = pair_geometry(coord, box, self.rcut)
        count = len(coord)
        feat = np.zeros((count, len(self.sigmas)))
        for k, width in enumerate(self.sigmas):
            weight = np.exp(-((distance / width) ** 2))
            feat[:, k] = np.bincount(
                first, weights=weight, minlength=count
            ) + np.bincount(second, weights=weight, minlength=count)
        return feat

    def training_terms(
        self, coord: np.ndarray, box: np.ndarray, uparam: np.ndarray
    ) -> FourArrays:
        """Build per-frame normal equations for leave-one-out validation."""
        feat = self.featurize(coord, box)
        target_u = np.asarray(uparam, float)

        # Center each frame to remove its unknown offset.
        features, target = (
            (feat - feat.mean(0), target_u - target_u.mean())
            if self.fixed_effects
            else (feat, target_u)
        )
        return feat, target_u, features.T @ features, features.T @ target

    def solve(self, gram: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        """Scale the ridge penalty by the mean diagonal of the Gram matrix."""
        scale = np.trace(gram) / len(rhs)
        return np.linalg.solve(
            gram + self.ridge * (scale or 1.0) * np.eye(len(rhs)), rhs
        )

    def fit(
        self, frames: Iterable[dict[str, np.ndarray]], *, leave_one_out: bool = False
    ) -> DensityUMap:
        """Fit the radial coefficients and optionally cache held-out predictions."""
        terms = [
            self.training_terms(frame["R"], frame["box"], frame["U"])
            for frame in frames
        ]
        if not terms or (leave_one_out and len(terms) < 2):
            raise ValueError("Insufficient frames for the requested fit.")
        gram = sum(term[2] for term in terms)
        rhs = sum(term[3] for term in terms)
        self.coef_ = self.solve(gram, rhs)
        self.intercept_ = float(
            np.mean(
                [
                    (target_u - features @ self.coef_).mean()
                    for features, target_u, _, _ in terms
                ]
            )
        )
        if leave_one_out:
            pred = [
                features @ self.solve(gram - frame_gram, rhs - vector)
                for features, _, frame_gram, vector in terms
            ]
            self.loo_centered_ = np.concatenate(
                [prediction - prediction.mean() for prediction in pred]
            )
        return self

    def predict(self, coord: np.ndarray, box: np.ndarray) -> np.ndarray:
        """Predict one Hubbard U value per atom in eV."""
        if self.coef_ is None:
            raise RuntimeError("Fit the density model before evaluating it.")
        return self.featurize(coord, box) @ self.coef_ + self.intercept_

    def pair_slopes(self, coord: np.ndarray, box: np.ndarray) -> Slopes:
        """Compute both endpoint derivatives with respect to each pair distance."""
        if self.coef_ is None:
            raise RuntimeError("Fit the density model before evaluating it.")
        first, second, distance, rhat = pair_geometry(coord, box, self.rcut)
        weight = np.zeros_like(distance)
        for coefficient, width in zip(self.coef_, self.sigmas, strict=True):
            weight += (
                coefficient
                * (-2.0 * distance / width**2)
                * np.exp(-((distance / width) ** 2))
            )
        return first, second, distance, rhat, weight, weight.copy()


def force_correction(
    n_atoms: int,
    response: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    rhat: np.ndarray,
    g_i: np.ndarray,
    g_j: np.ndarray,
) -> np.ndarray:
    """Contract the site responses with radial derivatives in eV/angstrom."""
    weights = response[first] * g_i + response[second] * g_j
    force = np.zeros((n_atoms, 3))
    fpair = weights[:, None] * rhat

    # Repeated indices must accumulate. Each pair conserves total momentum.
    np.add.at(force, first, fpair)
    np.add.at(force, second, -fpair)
    return force


def virial_correction(
    first: np.ndarray,
    second: np.ndarray,
    distance: np.ndarray,
    rhat: np.ndarray,
    g_i: np.ndarray,
    g_j: np.ndarray,
    response: np.ndarray,
) -> np.ndarray:
    """Return the negative energy derivative under uniform strain in eV."""
    # The distance factor converts the radial derivative to a strain derivative.
    weights = (response[first] * g_i + response[second] * g_j) * distance

    return -np.einsum("p,pa,pb->ab", weights, rhat, rhat)


def stress_correction(
    first: np.ndarray,
    second: np.ndarray,
    distance: np.ndarray,
    rhat: np.ndarray,
    g_i: np.ndarray,
    g_j: np.ndarray,
    response: np.ndarray,
    volume: float,
) -> np.ndarray:
    """Convert the virial to tensile stress by dividing by negative volume."""
    return (
        -virial_correction(first, second, distance, rhat, g_i, g_j, response) / volume
    )


def jacobian_from_pairs(
    n_atoms: int,
    first: np.ndarray,
    second: np.ndarray,
    rhat: np.ndarray,
    g_i: np.ndarray,
    g_j: np.ndarray,
) -> np.ndarray:
    """Return dU[i]/dR[a,k] with shape (n_atoms, n_atoms, 3)."""
    jacobian = np.zeros((n_atoms, n_atoms, 3))

    np.add.at(jacobian, (first, first), -g_i[:, None] * rhat)
    np.add.at(jacobian, (first, second), g_i[:, None] * rhat)

    np.add.at(jacobian, (second, second), g_j[:, None] * rhat)
    np.add.at(jacobian, (second, first), -g_j[:, None] * rhat)
    return jacobian


def energy_u(uparam: np.ndarray, response: np.ndarray) -> float:
    """Evaluate the linear energy contribution at fixed response."""
    return float(np.dot(response, np.asarray(uparam, float)))


def finite_difference_check(
    coord: np.ndarray,
    box: np.ndarray,
    response: np.ndarray,
    u_model: DensityUMap,
    delta: float = 1e-4,
    seed: int = 0,
    n_dirs: int = 3,
) -> tuple[float, list[float]]:
    """Check the force along random directions excluding rigid translation."""
    rng = np.random.default_rng(seed)
    first, second, distance, rhat, gi, gj = u_model.pair_slopes(coord, box)
    force = force_correction(len(coord), response, first, second, rhat, gi, gj)
    errs = []
    for _ in range(n_dirs):
        displacement = rng.normal(size=coord.shape)
        displacement -= displacement.mean(0)
        displacement *= delta / np.linalg.norm(displacement)

        fd = (
            energy_u(u_model.predict(coord + displacement, box), response)
            - energy_u(u_model.predict(coord - displacement, box), response)
        ) / 2.0
        ana = -float((force * displacement).sum())
        errs.append(abs(fd - ana) / max(abs(fd), abs(ana), 1e-12))
    return max(errs), errs


def strain_fd_check(
    coord: np.ndarray,
    box: np.ndarray,
    response: np.ndarray,
    u_model: DensityUMap,
    delta: float = 1e-5,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compare the analytic virial to symmetric strain differences."""
    first, second, distance, rhat, gi, gj = u_model.pair_slopes(coord, box)
    virial = virial_correction(first, second, distance, rhat, gi, gj, response)
    fd = np.zeros((3, 3))
    identity = np.eye(3)
    for row in range(3):
        for col in range(row, 3):
            displacement = (
                0.5
                * delta
                * (
                    np.outer(identity[row], identity[col])
                    + np.outer(identity[col], identity[row])
                )
            )

            # Strain the cell and coordinates together at fixed fractional positions.
            phi_p = energy_u(
                u_model.predict(
                    coord @ (identity + displacement), box @ (identity + displacement)
                ),
                response,
            )
            phi_m = energy_u(
                u_model.predict(
                    coord @ (identity - displacement), box @ (identity - displacement)
                ),
                response,
            )
            fd[row, col] = fd[col, row] = -(phi_p - phi_m) / (2.0 * delta)
    scale = max(np.abs(virial).max(), np.abs(fd).max(), 1e-12)
    return float(np.abs(virial - fd).max() / scale), virial, fd


def rotate_check(
    coord: np.ndarray,
    box: np.ndarray,
    response: np.ndarray,
    u_model: DensityUMap,
    seed: int = 1,
) -> float:
    """Return the largest force discrepancy after rotating the whole cell."""
    rng = np.random.default_rng(seed)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1

    first, second, distance, rhat, gi, gj = u_model.pair_slopes(coord, box)
    original = force_correction(len(coord), response, first, second, rhat, gi, gj)

    i2, j2, distance_rot, rhat2, gi2, gj2 = u_model.pair_slopes(
        coord @ rotation.T, box @ rotation.T
    )
    rotated = force_correction(len(coord), response, i2, j2, rhat2, gi2, gj2)
    return float(np.abs(rotated - original @ rotation.T).max())


def check_translation(force: np.ndarray) -> float:
    """Return the largest absolute component of the net force."""
    return float(np.abs(force.sum(axis=0)).max())


def check_torque(
    coord: np.ndarray, force: np.ndarray, box: np.ndarray | None = None
) -> float:
    """Return the maximum residual torque of a nonperiodic cluster."""
    if box is not None:
        raise ValueError("Use rotate_check for periodic systems.")
    centered = np.asarray(coord, float) - np.mean(coord, axis=0)
    return float(np.abs(np.cross(centered, force).sum(axis=0)).max())
