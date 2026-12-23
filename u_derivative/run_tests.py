"""从 Fe 重标注数据计算做功残差、局域模型附加力和压强。运行 python run_tests.py。"""
import csv
import json
import os
from pathlib import Path

import numpy as np

if __package__:
    from . import ucorr
else:
    import ucorr

DensityUMap = ucorr.DensityUMap
force_correction = ucorr.force_correction
hubbard_slope = ucorr.hubbard_slope
virial_correction = ucorr.virial_correction

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("U_DERIV_ROOT", HERE.parent))
DATASET = Path(os.environ.get("U_DERIV_DATASET", ROOT / "atomic_data" / "atomic_data_relabeled"))
OUTDIR = HERE / "results"
SYSTEMS = ("1bar-300k", "1bar-1000k")
RY = ucorr.RY_TO_EV
EV_A3_TO_KBAR = 1602.17662


def load():
    """按原始帧号对齐筛选后的数组和 QE 输出，防止跳帧后误配。"""
    outputs = json.loads((ROOT / "analysis_summary.json").read_text(encoding="utf8"))["outputs"]
    data = {}
    for name in SYSTEMS:
        path = DATASET / name / "set.000"
        R, box, U, E, F, fp = (np.load(path / f"{key}.npy") for key in
                               ("coord", "box", "uparam", "energy", "force", "fparam"))
        records = sorted((int(k.split("/")[1].split("_")[1]), v) for k, v in outputs.items()
                         if k.startswith(name + "/") and k.endswith("/Fe.scf_new.out")
                         and v.get("has_binding_block") and v.get("converged"))
        ids = np.array([idx for idx, _ in records])
        if len(np.unique(ids)) != len(records) or any(len(a) != len(ids) for a in (R, box, U, E, F, fp)):
            raise ValueError(f"{name} 的构型与收敛输出数量或编号不匹配")
        # 重标注转换采用 13.605693009 eV/Ry，允许不同常数最后几位的舍入差异。
        reference = np.array([v["e_free_binding_ry"] for _, v in records]) * RY
        np.testing.assert_allclose(E, reference, atol=2e-6, rtol=0, err_msg=name)
        hub = np.array([v["hubbard_energy"] for _, v in records])
        X = np.stack([hubbard_slope(h, u) for h, u in zip(hub, U)])
        box = box.reshape(-1, 3, 3)
        data[name] = dict(R=R.reshape(*U.shape, 3), box=box, U=U, E=E, F=F.reshape(*U.shape, 3),
                          ids=ids, fparam=fp, Ehub_ry=hub, X=X, V=np.abs(np.linalg.det(box)),
                          P_kbar=np.array([v["pressure_kbar"] for _, v in records]))
    return data


def example_frame():
    d = load()[SYSTEMS[0]]
    return tuple(d[key][0] for key in ("R", "box", "U", "X"))


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def mic_disp(Ra, Rb, box):
    """按起始晶胞的分数坐标处理周期跨界，支持批量近正交晶胞。"""
    dr = Rb - Ra
    return dr - np.rint(dr @ np.linalg.inv(box)) @ box


def calibrate_X(data):
    """汇总同帧等分近似下的平均响应和整胞响应。"""

    res = {}
    for sysname, d in data.items():
        X = d["X"]
        res[sysname] = dict(
            X_per_atom_mean=float(X.mean()),        # 逐原子 X 的平均（≈0.62）
            X_per_atom_sd=float(X.std()),           # 它在帧间的散布（越小越稳）
            X_total_mean=float(X.sum(1).mean()),    # 整胞 ΣX（≈9.9）
            X_total_sd=float(X.sum(1).std()),
            Ehub_eV=float(d["Ehub_ry"].mean() * RY),  # Hubbard 能量（Ry→eV）
            sumU_eV=float(d["U"].sum(1).mean()),      # ΣU（eV）
        )
    return res


# ---------------------------------------------------------------------------
# [B] 能量通道：E = E_geom + Φ(U)
# ---------------------------------------------------------------------------
def energy_channel(data):
    """固定跨帧平均 X，再比较能量和 ΣU，避免逐帧回代得到 Hubbard 能量本身。"""

    res = {}
    for sysname, d in data.items():
        X = d["X"]
        xbar = float(X.mean())                  # 按体系取平均响应
        phi = xbar * d["U"].sum(1)              # Φ = X̄·ΣU，逐帧
        e_geom = d["E"] - phi                   # 扣掉 U 通道后剩下的能量
        # 定容回归 E ~ [1, V, ΣU]：控制体积后再看 ΣU 的斜率，避免体积效应的混淆
        A = np.c_[np.ones(len(d["E"])), d["V"], d["U"].sum(1)]
        coef, *_ = np.linalg.lstsq(A, d["E"], rcond=None)   # 最小二乘：系数[2] 就是 dE/dΣU
        res[sysname] = dict(
            Xbar=xbar,
            dE_dsumU_reg=float(coef[2]),        # 定性检验：应和 X̄ 接近
            E_sd=float(d["E"].std()),           # 能量标签自身的波动
            Phi_sd=float(phi.std()),            # U 通道的波动
            Phi_range=float(phi.max() - phi.min()),
            E_geom_sd=float(e_geom.std()),      # 扣掉 U 通道后的剩余波动
            corr_E_Phi=float(np.corrcoef(d["E"], phi)[0, 1]),
            r2_E_phi=float(np.corrcoef(d["E"], phi)[0, 1] ** 2),  # 相关系数平方
        )
    return res


# ---------------------------------------------------------------------------
# [C] 沿轨迹的做功平衡（不需要任何 U 模型）
# ---------------------------------------------------------------------------
def pair_terms(d, delta_force=None):
    """两种独立检验共用同一批相邻有效帧、位移和梯形积分权重。"""
    dr = mic_disp(d["R"][:-1], d["R"][1:], d["box"][:-1])

    def work(force):
        return np.einsum("fai,fai->f", (force[:-1] + force[1:]) / 2, dr)

    dE = np.diff(d["E"])
    W = work(d["F"])
    # 沿用原报告的左端 X。标签 ΔU 包含帧间漂移，不能当作模型梯度做功。
    phi = np.einsum("fi,fi->f", d["X"][:-1], np.diff(d["U"], axis=0))
    left, right = d["ids"][:-1], d["ids"][1:]
    terms = dict(start=left, end=right, gap=right - left > 1,
                 dR_A=np.linalg.norm(dr, axis=(1, 2)), dE_eV=dE, W_eV=W, dPhi_eV=phi,
                 before_eV=dE + W, after_eV=dE + W - phi)
    if delta_force is not None:
        # ΔF 已含负号，因此修正力的机械功应加到原残差上，不能再扣一次 ΔΦ。
        terms["dW_model_eV"] = work(delta_force)
        terms["model_eV"] = dE + W + terms["dW_model_eV"]
    return terms


def balance_stats(t):
    r0, r1, phi = t["before_eV"], t["after_eV"], t["dPhi_eV"]
    result = dict(n_pairs=len(r0), dE_rms=rms(t["dE_eV"]), W_rms=rms(t["W_eV"]),
                  dPhi_rms=rms(phi), dR_rms=float(t["dR_A"].mean()),
                  resid_without=rms(r0), resid_with=rms(r1),
                  var_explained=1 - (rms(r1) / rms(r0))**2,
                  corr_resid_dPhi=float(np.corrcoef(r0, phi)[0, 1]),
                  fitted_slope=float(np.polyfit(phi, r0, 1)[0]),
                  force_equiv_component=rms(phi) / rms(t["dR_A"]))
    if "model_eV" in t:
        result.update(resid_model=rms(t["model_eV"]), model_work_rms=rms(t["dW_model_eV"]))
    return result


def work_balance(data):
    return {name: balance_stats(pair_terms(d)) for name, d in data.items()}


def fit_surrogate(data, ridge=1e-8, fixed_effects=True, sigmas=None):
    frames = [dict(R=r, box=b, U=u, sys=name, idx=k) for name, d in data.items()
              for k, (r, b, u) in enumerate(zip(d["R"], d["box"], d["U"]))]
    kw = {} if sigmas is None else dict(sigmas=sigmas)
    model = DensityUMap(ridge=ridge, fixed_effects=fixed_effects, **kw).fit(frames, leave_one_out=True)
    target = np.concatenate([f["U"] - f["U"].mean() for f in frames])
    error = rms(target - model.loo_centered_)
    return model, frames, 1 - (error / rms(target))**2, error


def corrections(d, model):
    """一次遍历求出每帧的力和 virial，同时逐原子核对链式求导的负号与下标。"""
    delta, virial, j_rms = [], [], []
    for R, box, X in zip(d["R"], d["box"], d["X"]):
        i, j, r, direction, gi, gj = model.pair_slopes(R, box)
        J = ucorr.jacobian_from_pairs(len(R), i, j, direction, gi, gj)
        # J[i,a,k] 为原子 a 沿 k 方向移动时第 i 个 U 的变化率，单位 eV/Å。
        df = -np.einsum("i,iak->ak", X, J)
        pair = force_correction(len(R), X, i, j, direction, gi, gj)
        np.testing.assert_allclose(df, pair, atol=1e-12, rtol=0)
        np.testing.assert_allclose(df.sum(0), 0, atol=1e-12)
        delta.append(df)
        virial.append(virial_correction(i, j, r, direction, gi, gj, X))
        j_rms.append(rms(J))
    return np.array(delta), np.array(virial), np.array(j_rms)


def force_rows(name, d, delta):
    for k, (idx, f, df) in enumerate(zip(d["ids"], d["F"], delta)):
        norms = np.linalg.norm(df, axis=1)
        base = rms(np.linalg.norm(f, axis=1))
        yield dict(sys=name, frame=k, dF_rms=rms(norms), dF_max=norms.max(), F_rms=base,
                   ratio=rms(norms)/base if base else None, net_force=ucorr.check_translation(df), source_frame=int(idx))


def atomic_rows(name, d, delta):
    """每个原子导出三维矢量。模长变化有正负，与附加力模长不同。"""
    for k, idx in enumerate(d["ids"]):
        for a, (f, df) in enumerate(zip(d["F"][k], delta[k])):
            row = dict(sys=name, frame=k, source_frame=idx, atom=a+1, U_eV=d["U"][k, a],
                       X=d["X"][k, a])
            for label, vec in (("F", f), ("dF", df), ("total", f+df)):
                row.update({f"{label}_{axis}": value for axis, value in zip("xyz", vec)})
                row[label + "_norm"] = np.linalg.norm(vec)
            row["norm_change"] = row["total_norm"] - row["F_norm"]
            yield row


def stress_stats(d, virial):
    # 沿用原报告的体积加权平均。压力 p = −tr(σ)/3，正值表示压缩。
    sig = -virial.mean(0) / d["V"].mean() * EV_A3_TO_KBAR
    return dict(sigma_iso_kbar=-np.trace(sig)/3, sigma_component_kbar=np.abs(np.diag(sig)).mean(),
                dft_pressure_mean_kbar=d["P_kbar"].mean(),
                kbar_per_eV_A3_per_atom=d["X"].sum(1).mean()*EV_A3_TO_KBAR)


def validation(data, model):
    """职责：在真实数据的一帧上跑四个自检，返回原始误差。

    输入：data（取 300 K 第 0 帧）、model（用来提供解析梯度）
    输出：dict，字段含义见 ucorr 里对应函数的 docstring。
    """
    d = data["1bar-300k"]
    X = d["X"][0]    # 这一帧的 X
    R, box = d["R"][0], d["box"][0]
    fd_err, errs = ucorr.finite_difference_check(R, box, X, model)   # ① 力差分
    vfd_err, W, Wfd = ucorr.strain_fd_check(R, box, X, model)        # ② virial 应变差分
    ii, jj, r, rhat, gi, gj = model.pair_slopes(R, box)
    dF = force_correction(len(R), X, ii, jj, rhat, gi, gj)           # 用来量净力
    return dict(
        fd_max_rel_err=float(fd_err),
        fd_errs=[float(e) for e in errs],
        net_force=ucorr.check_translation(dF),                       # ③ 净力
        rotation_err=ucorr.rotate_check(R, box, X, model),           # ④ 转动协变
        strain_fd_rel_err=float(vfd_err),
        virial_analytic=[float(x) for x in W.ravel()],               # 留给人工核对
        virial_fd=[float(x) for x in Wfd.ravel()],
        force_scale=float(np.sqrt((dF ** 2).sum(1).mean())),
    )


# ---------------------------------------------------------------------------
def write_csv(name, rows, folder=None):
    folder = OUTDIR if folder is None else folder
    with (folder / name).open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_fe(model, *, batch_size=8, output=None):
    """评估已加载的 DeepU 原子模式模型。结果与高斯参考模型分开保存。"""
    import torch

    if model.mode != "atomic" or model.training or model.mlu.training or model.energy_model.training:
        raise ValueError("Fe 评估要求 atomic 模式，请先调用 model.eval()")
    if batch_size < 1:
        raise ValueError("batch_size 必须为正")
    type_id = list(model.energy_model.get_type_map()).index("Fe")
    param = next(model.energy_model.parameters())
    frames, atoms, stats = [], [], {}
    if __package__:
        from .qe_response import collect
    else:
        from qe_response import collect
    for name, d in collect(load()).items():
        batches = []
        for start in range(0, len(d["R"]), batch_size):
            sl = slice(start, start + batch_size)
            r, h, t, u = (torch.as_tensor(d[k][sl], device=param.device, dtype=param.dtype)
                          for k in ("R", "box", "fparam", "U"))
            types = torch.full(u.shape, type_id, device=r.device, dtype=torch.long)
            # 只有传入标签 U 的路径可直接与当前 QE 固定 U 力比较。
            fixed = model(r, types, h, fparam=t, uparam=u)
            pred = model(r, types, h, fparam=t)
            fields = (pred["uparam"].squeeze(-1), pred["dE_dU"].squeeze(-1),
                      pred["force_fixed_u"], pred["force_u"], pred["virial_u"],
                      fixed["force"], fixed["energy"], fixed["dE_dU"].squeeze(-1))
            batches.append([x.detach().cpu().numpy() for x in fields])
        U, X, F, df, dw, ref_force, ref_energy, ref_x = map(np.concatenate, zip(*batches))
        actual = dict(ids=d["ids"], F=F, U=U, X=X)
        frames.extend(force_rows(name, actual, df))
        atoms.extend(atomic_rows(name, actual, df))
        stats[name] = dict(n_frames=len(U), fixed_label_dedu_rmse=rms(ref_x - d["X"]),
                           U_rmse_eV=rms(U - d["U"]),
                           fixed_label_force_component_rmse_eV_A=rms(ref_force - d["F"]),
                           fixed_label_energy_rmse_eV_cell=rms(ref_energy.reshape(-1) - d["E"]),
                           force_u_vector_rms_eV_A=rms(np.linalg.norm(df, axis=-1)),
                           virial_u_component_rms_eV=rms(dw))
    folder = OUTDIR / "deepmd" if output is None else Path(output)
    if folder.resolve() == OUTDIR.resolve():
        raise ValueError("请选择独立的模型结果子目录，以免覆盖参考结果")
    folder.mkdir(parents=True, exist_ok=True)
    write_csv("per_atom.csv", atoms, folder)
    write_csv("per_frame.csv", frames, folder)
    (folder / "metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False), encoding="utf8")
    return stats


def analyze():
    data = load()
    model, _, r2, rmse = fit_surrogate(data)
    result = dict(X_calibration=calibrate_X(data), energy_channel=energy_channel(data),
                  surrogate=dict(r2_within_frame=r2, rmse_eV=rmse, coef=model.coef_.tolist(),
                                 sigmas=model.sigmas, rcut=model.rcut, ridge=model.ridge),
                  work_balance={}, force={}, stress={}, validation=validation(data, model))
    atoms, pairs = [], []
    for name, d in data.items():
        df, virial, j_rms = corrections(d, model)
        terms = pair_terms(d, df)
        stats = balance_stats(terms)
        result["work_balance"][name] = stats
        result["stress"][name] = stress_stats(d, virial)
        rows = list(force_rows(name, d, df))
        result["force"][name] = rows
        atoms.extend(atomic_rows(name, d, df))
        pairs.extend(dict(sys=name, pair=k+1, **dict(zip(terms, values)))
                     for k, values in enumerate(zip(*terms.values())))
        if name == SYSTEMS[0]:
            # 与原报告相同，每四帧采一次样。线性模型的梯度和力随系数同比缩放。
            sj = j_rms[::4].mean()
            sf = np.mean([r["dF_rms"] for r in rows[::4]])
            trajectory = rms(np.diff(d["U"], axis=0)) / rms(terms["dR_A"])
            result["scaling"] = dict(sigma_traj=trajectory, extrapolated_force=trajectory*sf/sj,
                                     table=[dict(alpha=a, sigma_u=a*sj, dF_rms=a*sf, ratio=sf/sj)
                                            for a in (0.5, 1., 2., 4.)])
        print(name, stats)
    result["ridge_scan"] = []
    for ridge in (1e-10, 1e-8, 1e-6, 1e-4):
        alt, _, cv, _ = fit_surrogate(data, ridge=ridge)
        norms = [row["dF_rms"] for name, d in data.items()
                 for row in force_rows(name, d, corrections(d, alt)[0])]
        result["ridge_scan"].append(dict(ridge=ridge, cv_r2=cv, dF_rms=np.mean(norms)))
    OUTDIR.mkdir(exist_ok=True)
    write_csv("per_frame.csv", [row for group in result["force"].values() for row in group])
    write_csv("per_atom.csv", atoms)
    write_csv("per_pair.csv", pairs)
    for name, obj in (("summary", result), ("validation", result["validation"])):
        (OUTDIR / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    return result


if __name__ == "__main__":
    analyze()
    if __package__:
        from .make_figure import main
    else:
        from make_figure import main
    main()
