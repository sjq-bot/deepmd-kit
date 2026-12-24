# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check the PyTorch adapter against finite differences and energy gradients."""

from __future__ import (
    annotations,
)

import unittest
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

if TYPE_CHECKING:
    from torch import (
        Tensor,
        nn,
    )

    from .deepmd_bridge import (
        DeepU,
    )
    from .run_tests import (
        Dataset,
    )


def build_pair(mode: str) -> DeepU:
    """Construct small seeded MLU and energy models for derivative tests."""
    from deepmd.pt.model.model import (
        get_model,
    )

    from .deepmd_bridge import (
        DeepU,
    )

    def build(kind: str, **params: Any) -> nn.Module:
        return get_model(
            {
                "type_map": ["Fe"],
                "descriptor": {
                    "type": "se_e2_a",
                    "sel": [32],
                    "rcut": 3.5,
                    "rcut_smth": 3.0,
                    "neuron": [4, 8],
                    "axis_neuron": 2,
                    "seed": 12,
                },
                "fitting_net": dict(type=kind, neuron=[8, 8], seed=27, **params),
            }
        ).double()

    mlu = build("mlu", intensive=mode == "frame", numb_fparam=1)

    # A nonempty default enables the scalar U input in the energy fitting.
    energy = build("ener", uparam_mode=mode, default_uparam=3.4)
    return DeepU(mlu, energy)


def check(
    model: DeepU, coord: Tensor, types: Tensor, cell: Tensor, fp: Tensor, labels: Tensor
) -> dict[str, float]:
    """Check fixed and predicted U, periodic images and parameter gradients."""
    import torch

    from deepmd.pt.utils.nlist import (
        extend_input_and_build_neighbor_list,
    )

    errors = {}

    def compare(key: str, actual: Tensor, expected: Tensor, atol: float = 1e-9) -> None:
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=atol)
        errors[key] = float((actual - expected).detach().abs().max())

    model.eval()
    out = model(coord.flatten(1), types, cell.flatten(1), fp)
    u_values = out["uparam"].detach()
    if out["force_u"].abs().max() < 1e-9:
        raise AssertionError("The fixture must have a nonzero force correction.")

    fixed = model(coord, types, cell, fp, uparam=u_values)
    compare("fixed_force", out["force_fixed_u"], fixed["force"])
    compare("fixed_virial", out["virial_fixed_u"], fixed["virial"])
    if model.mode == "atomic":
        ref = model.energy_model(coord, types, cell, uparam=labels)
        from_label = model(coord, types, cell, fp, uparam=labels)
        compare("qe_label_route", from_label["force"], ref["force"])
    compare("net_force_u", out["force_u"].sum(1), torch.zeros_like(coord[:, 0]))

    def energy(positions: Tensor, box: Tensor, value: Tensor | None) -> Tensor:
        return (
            model(positions, types, box, fp, uparam=value)["energy"]
            .detach()
            .reshape(-1)
        )

    step = 1e-5
    eye = torch.eye(3, dtype=coord.dtype, device=coord.device)
    differences = {}
    for kind, value in (("total", None), ("fixed_u", u_values)):
        force = out["force" if value is None else "force_fixed_u"]
        virial = out["virial" if value is None else "virial_fixed_u"]

        fd = []
        for axis in range(3):
            delta_coord = torch.zeros_like(coord)
            delta_coord[:, 0, axis] = step
            fd.append(
                (
                    energy(coord - delta_coord, cell, value)
                    - energy(coord + delta_coord, cell, value)
                )
                / (2 * step)
            )
        differences[kind] = torch.stack(fd, 1)
        compare("fd_force_" + kind, force[:, 0], differences[kind], 2e-8)
        fd = []
        # Apply the same affine perturbation to cell vectors and positions.
        for basis in torch.eye(9, dtype=coord.dtype, device=coord.device).reshape(
            9, 3, 3
        ):
            delta = step * basis.T
            em = energy(coord @ (eye - delta), cell @ (eye - delta), value)
            ep = energy(coord @ (eye + delta), cell @ (eye + delta), value)
            fd.append((em - ep) / (2 * step))
        compare("fd_virial_" + kind, virial, torch.stack(fd, 1), 2e-8)
    compare(
        "fd_force_u",
        out["force_u"][:, 0],
        differences["total"] - differences["fixed_u"],
        2e-8,
    )
    du = torch.zeros_like(u_values)
    du[:, 0] = step
    slope = (
        energy(coord, cell, u_values + du) - energy(coord, cell, u_values - du)
    ) / (2 * step)
    compare("fd_dE_dU", out["dE_dU"].reshape(len(coord), -1)[:, 0], slope, 2e-8)

    ext, at, mapping, nl = extend_input_and_build_neighbor_list(
        coord,
        types,
        model.mlu.get_rcut(),
        model.mlu.get_sel(),
        mixed_types=True,
        box=cell,
    )
    lower = model.forward_lower(ext, at, nl, mapping, fp)
    folded = torch.zeros_like(coord).scatter_add_(
        1, mapping[..., None].expand_as(ext), lower["extended_force"]
    )
    compare("ghost_force", folded, out["force"])
    compare("ghost_virial", lower["virial"], out["virial"])

    model.train()
    xyz = coord.detach().requires_grad_(True)
    pred = model(xyz, types, cell, fp)
    (grad,) = torch.autograd.grad(pred["energy"].sum(), xyz, retain_graph=True)
    compare("force_vs_energy_gradient", pred["force"], -grad)
    loss = pred["force"].square().mean() + pred["virial"].square().mean()
    loss.backward()
    for net in (model.mlu, model.energy_model):
        grads = [param.grad for param in net.parameters() if param.grad is not None]
        if (
            not grads
            or not all(grad_value.isfinite().all() for grad_value in grads)
            or not any(grad_value.abs().max() > 0 for grad_value in grads)
        ):
            raise AssertionError("Missing or nonfinite parameter gradients.")
    return errors


def verify(data: Dataset) -> dict[str, dict[str, float]]:
    """Check both U modes using the first frame of each system and all gradients."""
    import torch

    def tensor(key: str) -> Tensor:
        return torch.tensor(
            np.concatenate([system[key] for system in data.values()]),
            dtype=torch.float64,
        )

    coord, cell, fp, labels = [tensor(key) for key in ("R", "box", "fparam", "U")]
    types = torch.zeros(coord.shape[:2], dtype=torch.long)
    report = {}
    idx = np.cumsum([0] + [len(system["R"]) for system in data.values()])[:-1].tolist()
    for mode in ("atomic", "frame"):
        model = build_pair(mode)

        errors = check(
            model, *(array[idx] for array in (coord, types, cell, fp, labels))
        )
        if mode == "atomic":
            model.zero_grad(set_to_none=True)
            x_label = tensor("X")[idx]
            fixed, loss = model.response_loss(
                coord[idx],
                types[idx],
                cell[idx],
                fparam=fp[idx],
                u_label=labels[idx],
                dedu_label=x_label,
            )
            torch.testing.assert_close(
                loss, (fixed["dE_dU"].squeeze(-1) - x_label).square().mean()
            )
            loss.backward()
            grads = [
                param.grad
                for param in model.energy_model.parameters()
                if param.grad is not None
            ]
            if (
                not grads
                or not all(grad_value.isfinite().all() for grad_value in grads)
                or not any(grad_value.abs().max() > 0 for grad_value in grads)
            ):
                raise AssertionError("The response loss must reach the energy model.")
            if any(param.grad is not None for param in model.mlu.parameters()):
                raise AssertionError("Fixed U must isolate the MLU parameters.")
            errors["dedu_loss_backward_passed"] = True

        # Validate every atom without constructing the full coordinate Jacobian.
        peak = 0.0
        for start in range(0, len(coord), 8):
            sl = slice(start, start + 8)
            xyz = coord[sl].detach().requires_grad_(True)
            pred = model(xyz, types[sl], cell[sl], fp[sl])
            (grad,) = torch.autograd.grad(pred["energy"].sum(), xyz)
            torch.testing.assert_close(pred["force"], -grad, atol=1e-9, rtol=1e-6)
            peak = max(peak, float((grad + pred["force"].detach()).abs().max()))
        errors["all_frames_max_force_error"] = peak
        report[mode] = errors
    return report


def synthetic_frames() -> Dataset:
    """Generate asymmetric periodic cells with nonzero U derivatives."""
    coord = np.array(
        [[0.1, 0.2, 0.3], [2.4, 1.1, 0.7], [0.5, 2.1, 1.7], [2.7, 2.5, 2.4]]
    )
    return {
        "Fe": {
            "R": np.stack((coord, coord * 1.02)),
            "box": np.stack((np.eye(3) * 4.6, np.eye(3) * 4.7)),
            "fparam": np.array([[0.3], [1.0]]),
            "U": np.full((2, 4), 3.4),
            "X": np.full((2, 4), 0.6),
        }
    }


class TestDeepU(unittest.TestCase):
    def test_derivatives(self) -> None:
        """Exercise the atomic and frame paths with untrained networks."""
        verify(synthetic_frames())


if __name__ == "__main__":
    unittest.main()
