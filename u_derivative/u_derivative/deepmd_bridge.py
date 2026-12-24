# SPDX-License-Identifier: LGPL-3.0-or-later
"""Differentiate an MLU model coupled to a conditional energy model."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

if TYPE_CHECKING:
    from torch import (
        Tensor,
        nn,
    )


class _DeepUMixin:
    """Implement the two geometry paths for a PyTorch module."""

    def __init__(self, mlu: nn.Module, energy: nn.Module) -> None:
        super().__init__()
        self.mlu = mlu
        self.energy_model = energy
        self.mode = energy.get_uparam_mode()
        if energy.get_dim_uparam() == 0:
            raise ValueError("The energy model must accept U as an input.")
        if self.mode not in ("atomic", "frame") or energy.get_dim_uparam() != 1:
            raise ValueError("Only scalar atomic or frame U inputs are supported.")
        if mlu.get_var_name() != "uparam" or mlu.get_task_dim() != 1:
            raise ValueError("MLU must predict a scalar uparam.")
        if bool(mlu.get_intensive()) != (self.mode == "frame"):
            raise ValueError("MLU reduction must match the energy model U mode.")
        if list(mlu.get_type_map()) != list(energy.get_type_map()):
            raise ValueError("The two models must use the same type map.")
        if not energy.do_grad_r("energy") or not energy.do_grad_c("energy"):
            raise ValueError(
                "The energy model must derive forces and virials from energy."
            )

        self.training = energy.training

    def _shape(self, uparam_value: Tensor, nf: int, nloc: int) -> Tensor:
        shape = (nf, nloc, 1) if self.mode == "atomic" else (nf, 1)
        if uparam_value.shape not in (shape, shape[:-1]):
            raise ValueError(
                f"Expected {self.mode} U {shape}, got {tuple(uparam_value.shape)}."
            )
        return uparam_value.reshape(shape).contiguous()

    @staticmethod
    def _params(
        model: nn.Module,
        fparam: Tensor | None,
        aparam: Tensor | None,
        charge_spin: Tensor | None,
    ) -> dict[str, Tensor | None]:
        return {
            "fparam": fparam if model.get_dim_fparam() else None,
            "aparam": aparam if model.get_dim_aparam() else None,
            "charge_spin": charge_spin,
        }

    def forward(
        self,
        coord: Tensor,
        atype: Tensor,
        box: Tensor | None = None,
        fparam: Tensor | None = None,
        uparam: Tensor | None = None,
        aparam: Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute energy, forces and the global virial for batched coordinates.

        Parameters
        ----------
        coord : torch.Tensor
            Cartesian positions with shape (B, N, 3) or (B, 3N).
        atype : torch.Tensor
            Atom types of shape (B, N).
        box : torch.Tensor, optional
            Cell vectors of shape (B, 3, 3) or (B, 9).
        fparam : torch.Tensor, optional
            Frame parameters for models that consume them.
        uparam : torch.Tensor, optional
            Fixed U values. Omit to use differentiable MLU predictions.
        aparam : torch.Tensor, optional
            Atomic parameters for models that consume them.
        do_atomic_virial : bool
            Request atomic virials for explicit U only.
        charge_spin : torch.Tensor, optional
            Charge and spin parameters passed to the two models.

        Returns
        -------
        dict
            Energy outputs, fixed-U forces and virials, U and dE/dU.
            Predicted U also supplies the separate force and virial corrections.
        """
        return self._evaluate(
            coord,
            atype,
            box,
            fparam,
            uparam,
            aparam,
            do_atomic_virial,
            charge_spin,
            None,
        )

    def response_loss(
        self,
        coord: Tensor,
        atype: Tensor,
        box: Tensor | None,
        *,
        u_label: Tensor,
        dedu_label: Tensor,
        fparam: Tensor | None = None,
        aparam: Tensor | None = None,
        charge_spin: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> tuple[dict[str, Tensor], Tensor]:
        """Return fixed-U predictions and masked site response mean squared error."""
        import torch

        if self.mode != "atomic" or u_label is None:
            raise ValueError("Response supervision requires explicit atomic U labels.")
        if not self.training or not torch.is_grad_enabled():
            raise RuntimeError(
                "Response training requires training mode and gradients."
            )
        fixed = self(
            coord,
            atype,
            box,
            fparam=fparam,
            uparam=u_label,
            aparam=aparam,
            charge_spin=charge_spin,
        )
        response = fixed["dE_dU"]
        target = self._shape(dedu_label, *atype.shape).detach().to(response)
        valid = atype.ge(0).unsqueeze(-1)
        if mask is not None:
            valid = valid & self._shape(mask, *atype.shape).to(valid)
        if not valid.any() or not torch.isfinite(target[valid]).all():
            raise ValueError(
                "Provide finite response labels for at least one valid site."
            )
        if not response.requires_grad:
            raise RuntimeError("The response needs higher-order parameter gradients.")
        return fixed, (response[valid] - target[valid]).square().mean()

    def forward_lower(
        self,
        extended_coord: Tensor,
        extended_atype: Tensor,
        nlist: Tensor,
        mapping: Tensor | None = None,
        fparam: Tensor | None = None,
        uparam: Tensor | None = None,
        aparam: Tensor | None = None,
        do_atomic_virial: bool = False,
        comm_dict: dict[str, Tensor] | None = None,
        charge_spin: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Evaluate a shared neighbor list and leave ghost folding to the caller."""
        if comm_dict is not None:
            raise NotImplementedError("Distributed ghost exchange is not supported.")
        if uparam is None and (
            self.mlu.get_sel() != self.energy_model.get_sel()
            or self.mlu.get_rcut() != self.energy_model.get_rcut()
            or self.mlu.mixed_types() != self.energy_model.mixed_types()
        ):
            raise ValueError("Use forward for models with incompatible neighbor lists.")
        return self._evaluate(
            extended_coord,
            extended_atype,
            None,
            fparam,
            uparam,
            aparam,
            do_atomic_virial,
            charge_spin,
            (nlist, mapping),
        )

    def _evaluate(
        self,
        coord: Tensor,
        atype: Tensor,
        box: Tensor | None,
        fparam: Tensor | None,
        uparam: Tensor | None,
        aparam: Tensor | None,
        atom_virial: bool,
        spin: Tensor | None,
        lower: tuple[Tensor, Tensor | None] | None,
    ) -> dict[str, Tensor]:
        import torch

        if torch.is_inference_mode_enabled():
            raise RuntimeError("Use eval() outside inference mode to compute forces.")
        nf, nall = atype.shape
        nloc = nall if lower is None else lower[0].shape[1]
        if (
            coord.shape not in ((nf, 3 * nall), (nf, nall, 3))
            or not coord.is_floating_point()
        ):
            raise ValueError(
                "Expected floating coordinates of shape (B, N, 3) or (B, 3N)."
            )
        if box is not None and box.shape not in ((nf, 9), (nf, 3, 3)):
            raise ValueError("Expected cell shape (B, 9) or (B, 3, 3).")
        if atom_virial and uparam is None:
            raise NotImplementedError("Predicted U supports only a global virial.")
        with torch.enable_grad():
            return self._differentiate(
                coord,
                atype,
                box,
                fparam,
                uparam,
                aparam,
                atom_virial,
                spin,
                lower,
                nloc,
            )

    def _differentiate(
        self,
        coord: Tensor,
        atype: Tensor,
        box: Tensor | None,
        fparam: Tensor | None,
        uparam: Tensor | None,
        aparam: Tensor | None,
        atom_virial: bool,
        spin: Tensor | None,
        lower: tuple[Tensor, Tensor | None] | None,
        nloc: int,
    ) -> dict[str, Tensor]:
        import torch

        nf, nall = atype.shape
        xyz = coord.reshape(nf, nall, 3).contiguous()
        cell = None if box is None else box.reshape(nf, 3, 3).contiguous()

        def call(
            model: nn.Module, positions: Tensor, lattice: Tensor | None, **kwargs: Any
        ) -> dict[str, Tensor]:
            args = self._params(model, fparam, aparam, spin)
            if lower is None:
                return model(positions, atype, box=lattice, **args, **kwargs)
            return model.forward_lower(
                positions, atype, lower[0], mapping=lower[1], **args, **kwargs
            )

        if uparam is not None:
            # Explicit labels must not carry a coordinate gradient into the force.
            uparam_value = self._shape(uparam, nf, nloc).detach().requires_grad_(True)
        else:
            # Strain only the MLU path. Row vectors transform with the transpose
            # so the virial uses the same component order as DeePMD.
            positions = xyz.clone().requires_grad_(True)
            eps = xyz.new_zeros((nf, 3, 3), requires_grad=True)
            transform = torch.eye(
                3, device=positions.device, dtype=positions.dtype
            ) + eps.transpose(1, 2)
            lattice = None if cell is None else cell @ transform
            pred = call(self.mlu, positions @ transform, lattice)
            key = "atom_uparam" if self.mode == "atomic" else "uparam"
            uparam_value = self._shape(pred[key], nf, nloc)
            if not uparam_value.requires_grad:
                raise RuntimeError(
                    "The MLU prediction must retain its coordinate gradient."
                )

        # Use separate coordinates so the energy path holds U fixed.
        result = dict(
            call(
                self.energy_model,
                xyz.clone(),
                cell,
                uparam=uparam_value,
                do_atomic_virial=atom_virial,
            )
        )
        force_key = "force" if lower is None else "extended_force"
        fixed, virial = result[force_key], result["virial"]
        (response,) = torch.autograd.grad(
            result["energy"].sum(),
            uparam_value,
            create_graph=self.training,
            retain_graph=True,
        )
        result.update(
            uparam=uparam_value,
            dE_dU=response,
            force_fixed_u=fixed,
            virial_fixed_u=virial,
        )
        if uparam is not None:
            return result

        # Contract the Jacobian with dE/dU directly. Differentiating their
        # product would introduce an extra U times the response gradient.
        coord_grad, strain_grad = torch.autograd.grad(
            uparam_value,
            (positions, eps),
            grad_outputs=response,
            create_graph=self.training,
            retain_graph=self.training,
        )
        result["force_u"] = -coord_grad
        result["virial_u"] = -strain_grad.reshape(nf, 9)
        result[force_key] = fixed + result["force_u"]
        result["virial"] = virial + result["virial_u"]
        return result


if TYPE_CHECKING:

    class DeepU(_DeepUMixin, nn.Module):
        pass


def __getattr__(name: str) -> type[nn.Module]:
    """Load the PyTorch base class only when the adapter is requested."""
    if name != "DeepU":
        raise AttributeError(name)
    from torch import (
        nn,
    )

    class DeepU(_DeepUMixin, nn.Module):
        """Couple two DeePMD models with a differentiable Hubbard U.

        Parameters
        ----------
        mlu : torch.nn.Module
            Predict atomic or frame U in eV from the input geometry.
        energy : torch.nn.Module
            Evaluate the energy at a supplied U with the same type map.

        Notes
        -----
        Passing uparam selects fixed-U forces. Otherwise the result includes
        force_u and virial_u in addition to the corrected totals.
        """

    DeepU.__qualname__ = "DeepU"
    globals()[name] = DeepU
    return DeepU
