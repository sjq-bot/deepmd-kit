"""PyTorch eager bridge for wccc-phys/deepmd-kit dp+u-dev (4063e36a).

Connect a scalar MLU PropertyModel to a conservative EnergyModel. No DeePMD
imports are needed until the caller constructs the two models. Units: eV, Å.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class DeepU(nn.Module):
    """Predicted U by default. Supplying uparam explicitly selects fixed-U labels.

    Two independent geometry branches are essential: DeepMD differentiates
    energy with respect to its own extended coordinates. The MLU contribution
    must be added exactly once, even when the two networks share weights.
    """

    def __init__(self, mlu: nn.Module, energy: nn.Module):
        super().__init__()
        self.mlu = mlu
        self.energy_model = energy
        self.mode = energy.get_uparam_mode()
        if energy.get_dim_uparam() == 0:
            raise ValueError("能量模型未开启 U 输入。4063e36a 需指定非空 default_uparam，"
                             "仅设置 numb_uparam=1 无效。已有无 U 权重须重新训练。")
        if self.mode not in ("atomic", "frame") or energy.get_dim_uparam() != 1:
            raise ValueError("需要标量 U 的 atomic 或 frame 能量模型，不支持 orbital / 多通道")
        if mlu.get_var_name() != "uparam" or mlu.get_task_dim() != 1:
            raise ValueError("需要输出标量 uparam 的 MLU 模型")
        if bool(mlu.get_intensive()) != (self.mode == "frame"):
            raise ValueError("MLU 的 intensive 与能量模型的 uparam_mode 不一致")
        if list(mlu.get_type_map()) != list(energy.get_type_map()):
            raise ValueError("MLU 与能量模型的元素顺序不同")
        if not energy.do_grad_r("energy") or not energy.do_grad_c("energy"):
            raise ValueError("仅支持由能量求力和 virial 的 EnergyModel")
        # 默认遵循用户传入的能量模型模式，避免 eval 下创建多余的高阶计算图。
        self.training = energy.training

    def _shape(self, u: Tensor, nf: int, nloc: int) -> Tensor:
        shape = (nf, nloc, 1) if self.mode == "atomic" else (nf, 1)
        if u.shape not in (shape, shape[:-1]):
            raise ValueError(f"{self.mode} 模式需要 U 形状 {shape}，收到 {tuple(u.shape)}")
        return u.reshape(shape).contiguous()

    @staticmethod
    def _params(model, fparam, aparam, charge_spin):
        # 温度可以只参与 MLU，不能把温度误拼到 U 的通道中。
        return dict(fparam=fparam if model.get_dim_fparam() else None,
                    aparam=aparam if model.get_dim_aparam() else None,
                    charge_spin=charge_spin)

    def forward(self, coord, atype, box=None, fparam=None, uparam=None,
                aparam=None, do_atomic_virial=False, charge_spin=None):
        """[B,N,3] 或 [B,3N] 坐标，返回 [B,N,3] 力和 [B,9] 全局 virial。"""
        return self._evaluate(coord, atype, box, fparam, uparam, aparam,
                              do_atomic_virial, charge_spin, None)

    def response_loss(self, coord, atype, box, *, u_label, dedu_label,
                      fparam=None, aparam=None, charge_spin=None, mask=None):
        """在真实 U 上监督 dE/dU。返回固定 U 的预测和未加权的逐原子 MSE。"""
        if self.mode != "atomic" or u_label is None:
            raise ValueError("逐原子响应监督要求 atomic 和显式的逐原子 U")
        if not self.training or not torch.is_grad_enabled():
            raise RuntimeError("训练 dE/dU 需要 model.train() 和开启梯度")
        fixed = self(coord, atype, box, fparam=fparam, uparam=u_label,
                     aparam=aparam, charge_spin=charge_spin)
        x = fixed["dE_dU"]
        target = self._shape(dedu_label, *atype.shape).detach().to(x)
        valid = atype.ge(0).unsqueeze(-1)
        if mask is not None:
            valid = valid & self._shape(mask, *atype.shape).to(valid)
        if not valid.any() or not torch.isfinite(target[valid]).all():
            raise ValueError("没有有效位点或 dE/dU 标签包含非有限值")
        if not x.requires_grad:
            raise RuntimeError("能量网络未保留 dE/dU 对参数的高阶梯度")
        return fixed, (x[valid] - target[valid]).square().mean()

    def forward_lower(self, extended_coord, extended_atype, nlist, mapping=None,
                      fparam=None, uparam=None, aparam=None, do_atomic_virial=False,
                      comm_dict=None, charge_spin=None):
        """单进程扩展坐标接口。两模型须共用兼容的邻居表，调用方负责 ghost 归并。"""
        if comm_dict is not None:
            raise NotImplementedError("跨进程 ghost 通信需要独立实现和验证")
        if uparam is None and (self.mlu.get_sel() != self.energy_model.get_sel()
                               or self.mlu.get_rcut() != self.energy_model.get_rcut()
                               or self.mlu.mixed_types() != self.energy_model.mixed_types()):
            raise ValueError("两套邻居表规格不同，请改用 forward 分别建表")
        return self._evaluate(extended_coord, extended_atype, None, fparam, uparam, aparam,
                              do_atomic_virial, charge_spin, (nlist, mapping))

    @torch.enable_grad()
    def _evaluate(self, coord, atype, box, fparam, uparam, aparam, atom_virial, spin, lower):
        if torch.is_inference_mode_enabled():
            raise RuntimeError("力需要 autograd，请用 eval()，不要使用 torch.inference_mode()")
        nf, nall = atype.shape
        nloc = nall if lower is None else lower[0].shape[1]
        if coord.shape not in ((nf, 3*nall), (nf, nall, 3)) or not coord.is_floating_point():
            raise ValueError("coord 必须为浮点 [B,N,3] 或 [B,3N]，与 atype 对齐")
        if box is not None and box.shape not in ((nf, 9), (nf, 3, 3)):
            raise ValueError("box 需要 [B,9] 或 [B,3,3]")
        if atom_virial and uparam is None:
            raise NotImplementedError("动态 U 只提供全局 virial，未定义逐原子分摊")
        xyz = coord.reshape(nf, nall, 3).contiguous()
        cell = None if box is None else box.reshape(nf, 3, 3).contiguous()

        def call(model, r, h, **kwargs):
            args = self._params(model, fparam, aparam, spin)
            if lower is None:
                return model(r, atype, box=h, **args, **kwargs)
            return model.forward_lower(r, atype, lower[0], mapping=lower[1], **args, **kwargs)

        if uparam is not None:
            # QE 标签训练时固定 U，刻意切断外部 U 可能携带的坐标依赖。
            u = self._shape(uparam, nf, nloc).detach().requires_grad_(True)
        else:
            # 只对 MLU 分支加虚拟应变。行向量按 R @ (I+ε)^T 变换，
            # 使 -dE/dε[k,j] 对齐分支的 force[k]*coord[j] 展平顺序。
            r = xyz.clone().requires_grad_(True)
            eps = xyz.new_zeros((nf, 3, 3), requires_grad=True)
            transform = torch.eye(3, device=r.device, dtype=r.dtype) + eps.transpose(1, 2)
            h = None if cell is None else cell @ transform
            pred = call(self.mlu, r @ transform, h)
            key = "atom_uparam" if self.mode == "atomic" else "uparam"
            u = self._shape(pred[key], nf, nloc)
            if not u.requires_grad:
                raise RuntimeError("MLU 输出已脱离计算图，无法求 ∂U/∂R")

        # 用独立的能量分支求固定 U 力，保留 U 输入处的可微归一化。
        result = dict(call(self.energy_model, xyz.clone(), cell, uparam=u,
                           do_atomic_virial=atom_virial))
        force_key = "force" if lower is None else "extended_force"
        fixed, virial = result[force_key], result["virial"]
        x, = torch.autograd.grad(result["energy"].sum(), u,
                                 create_graph=self.training, retain_graph=True)
        result.update(uparam=u, dE_dU=x, force_fixed_u=fixed, virial_fixed_u=virial)
        if uparam is not None:
            return result

        # VJP 直接计算 JᵀX，无需 N×N×3 的 Jacobian，也不会丢失角度方向分量。
        # 不对 (X*U).sum() 求导，避免额外产生 U*dX/dR。
        dr, de = torch.autograd.grad(u, (r, eps), grad_outputs=x,
                                     create_graph=self.training, retain_graph=self.training)
        result["force_u"] = -dr
        result["virial_u"] = -de.reshape(nf, 9)
        result[force_key] = fixed + result["force_u"]
        result["virial"] = virial + result["virial_u"]
        return result
