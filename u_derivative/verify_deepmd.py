"""在 dp+u-dev 的 PyTorch 环境下运行。仅做导数验收，随机权重不用于精度评估。"""
import json
from pathlib import Path

import numpy as np
import torch
from deepmd.pt.model.model import get_model
from deepmd.pt.utils.nlist import extend_input_and_build_neighbor_list

if __package__:
    from .deepmd_bridge import DeepU
    from .run_tests import load
    from .qe_response import collect
else:
    from deepmd_bridge import DeepU
    from run_tests import load
    from qe_response import collect


def build_pair(mode):
    """真实分支的微型 se_e2_a 网络，固定种子，不读取外部权重。"""
    def build(kind, **params):
        return get_model(dict(
            type_map=["Fe"],
            descriptor=dict(type="se_e2_a", sel=[32], rcut=3.5, rcut_smth=3.,
                            neuron=[4, 8], axis_neuron=2, seed=12),
            fitting_net=dict(type=kind, neuron=[8, 8], seed=27, **params),
        )).double()

    mlu = build("mlu", intensive=mode == "frame", numb_fparam=1)
    # 该分支用 default_uparam 是否为 None 决定是否创建 U 输入列。
    energy = build("ener", uparam_mode=mode, default_uparam=3.4)
    return DeepU(mlu, energy)


def check(model, r, types, cell, fp, labels):
    """比较完整能量差分、独立固定 U 差分、原始分支和 ghost 汇总。"""
    errors = {}

    def compare(key, actual, expected, atol=1e-9):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=atol)
        errors[key] = float((actual - expected).detach().abs().max())

    model.eval()
    out = model(r.flatten(1), types, cell.flatten(1), fp)
    u = out["uparam"].detach()
    if out["force_u"].abs().max() < 1e-9:
        raise AssertionError("测试需要非零附加力，检查模型或输入是否饱和")
    # 标签和预测 U 下的固定力都必须与 DeepMD 原模型一致。
    fixed = model(r, types, cell, fp, uparam=u)
    compare("fixed_force", out["force_fixed_u"], fixed["force"])
    compare("fixed_virial", out["virial_fixed_u"], fixed["virial"])
    if model.mode == "atomic":
        ref = model.energy_model(r, types, cell, uparam=labels)
        from_label = model(r, types, cell, fp, uparam=labels)
        compare("qe_label_route", from_label["force"], ref["force"])
    compare("net_force_u", out["force_u"].sum(1), torch.zeros_like(r[:, 0]))

    # 坐标与应变都按每个 batch 独立扰动，同时检查周期镜像跨晶胞的变化。
    def energy(x, h, value):
        return model(x, types, h, fp, uparam=value)["energy"].detach().reshape(-1)

    step = 1e-5
    eye = torch.eye(3, dtype=r.dtype, device=r.device)
    differences = {}
    for kind, value in (("total", None), ("fixed_u", u)):
        force = out["force" if value is None else "force_fixed_u"]
        virial = out["virial" if value is None else "virial_fixed_u"]
        # 逐分量检验选中原子的三维力，另用整批反向传播核对全量原子。
        fd = []
        for axis in range(3):
            d = torch.zeros_like(r)
            d[:, 0, axis] = step
            fd.append((energy(r-d, cell, value) - energy(r+d, cell, value))/(2*step))
        differences[kind] = torch.stack(fd, 1)
        compare("fd_force_" + kind, force[:, 0], differences[kind], 2e-8)
        fd = []
        for e in torch.eye(9, dtype=r.dtype, device=r.device).reshape(9, 3, 3):
            delta = step * e.T
            em = energy(r @ (eye-delta), cell @ (eye-delta), value)
            ep = energy(r @ (eye+delta), cell @ (eye+delta), value)
            fd.append((em-ep)/(2*step))
        compare("fd_virial_" + kind, virial, torch.stack(fd, 1), 2e-8)
    compare("fd_force_u", out["force_u"][:, 0], differences["total"] - differences["fixed_u"], 2e-8)
    du = torch.zeros_like(u)
    du[:, 0] = step
    slope = (energy(r, cell, u+du) - energy(r, cell, u-du))/(2*step)
    compare("fd_dE_dU", out["dE_dU"].reshape(len(r), -1)[:, 0], slope, 2e-8)

    ext, at, mapping, nl = extend_input_and_build_neighbor_list(
        r, types, model.mlu.get_rcut(), model.mlu.get_sel(), mixed_types=True, box=cell)
    lower = model.forward_lower(ext, at, nl, mapping, fp)
    folded = torch.zeros_like(r).scatter_add_(1, mapping[..., None].expand_as(ext),
                                             lower["extended_force"])
    compare("ghost_force", folded, out["force"])
    compare("ghost_virial", lower["virial"], out["virial"])

    model.train()
    xyz = r.detach().requires_grad_(True)
    pred = model(xyz, types, cell, fp)
    grad, = torch.autograd.grad(pred["energy"].sum(), xyz, retain_graph=True)
    compare("force_vs_energy_gradient", pred["force"], -grad)
    loss = pred["force"].square().mean() + pred["virial"].square().mean()
    loss.backward()
    for net in (model.mlu, model.energy_model):
        grads = [p.grad for p in net.parameters() if p.grad is not None]
        if not grads or not all(g.isfinite().all() for g in grads) or not any(g.abs().max() > 0 for g in grads):
            raise AssertionError("模型参数未获得有效梯度")
    return errors


def main():
    data = list(collect(load()).values())
    def tensor(key):
        return torch.tensor(np.concatenate([d[key] for d in data]), dtype=torch.float64)

    r, cell, fp, labels = map(tensor, ("R", "box", "fparam", "U"))
    # 随机网络没有训练得到的温度统计。仅对验收输入缩放以避免 tanh 饱和。
    fp = fp / 1000
    types = torch.zeros(r.shape[:2], dtype=torch.long)
    report = dict(target="dp+u-dev 4063e36a", torch=torch.__version__, n_frames=len(r),
                  weights="seeded untrained se_e2_a; derivative checks only", modes={})
    for mode in ("atomic", "frame"):
        model = build_pair(mode)
        idx = [0, len(data[0]["R"])]
        errors = check(model, *(t[idx] for t in (r, types, cell, fp, labels)))
        if mode == "atomic":
            model.zero_grad(set_to_none=True)
            x_label = tensor("X")[idx]
            fixed, loss = model.response_loss(r[idx], types[idx], cell[idx], fparam=fp[idx],
                                              u_label=labels[idx], dedu_label=x_label)
            torch.testing.assert_close(loss, (fixed["dE_dU"].squeeze(-1) - x_label).square().mean())
            loss.backward()
            grads = [p.grad for p in model.energy_model.parameters() if p.grad is not None]
            if not grads or not all(g.isfinite().all() for g in grads) or not any(g.abs().max() > 0 for g in grads):
                raise AssertionError("dE/dU 监督未回传到能量网络")
            if any(p.grad is not None for p in model.mlu.parameters()):
                raise AssertionError("固定 U 监督不应流入独立 MLU 网络")
            errors["dedu_loss_backward_passed"] = True
        # 不分配稠密 Jacobian。全部 Fe 构型直接比较复合能量的坐标梯度。
        peak = 0.
        for start in range(0, len(r), 8):
            sl = slice(start, start+8)
            xyz = r[sl].detach().requires_grad_(True)
            pred = model(xyz, types[sl], cell[sl], fp[sl])
            grad, = torch.autograd.grad(pred["energy"].sum(), xyz)
            torch.testing.assert_close(pred["force"], -grad, atol=1e-9, rtol=1e-6)
            peak = max(peak, float((grad + pred["force"].detach()).abs().max()))
        errors["all_frames_max_force_error"] = peak
        report["modes"][mode] = errors
    path = Path(__file__).resolve().parent / "results" / "deepmd_validation.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(path, report)


if __name__ == "__main__":
    main()
