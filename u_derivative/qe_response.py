"""从收敛的共线 QE Dudarev Fe-3d 输出构建逐原子 dE/dU，原数据只读。"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

if __package__:
    from . import run_tests as fe
else:
    import run_tests as fe


def dudarev_response(occupation):
    """输入 [..., 2, 5, 5]，返回每个 Fe 的标量响应。保留非对角元。"""
    n = np.asarray(occupation, dtype=np.float64)
    if n.shape[-3:] != (2, 5, 5) or not np.isfinite(n).all():
        raise ValueError("需要两个自旋通道的有限实数 5×5 Fe-3d 占据矩阵")
    if not np.allclose(n, n.swapaxes(-1, -2), atol=1e-8, rtol=0):
        raise ValueError("占据矩阵不对称")
    return 0.5 * np.trace(n - n @ n, axis1=-2, axis2=-1).sum(axis=-1)


def read_frame(path, u, hub_ry):
    """只读最后一次自洽计算结束后的矩阵，核对 QE 输出、U 标签和能量索引。"""
    text = Path(path).read_text(encoding="utf8", errors="replace")
    header, marker, final = text.rpartition("End of self-consistent calculation")
    if (not marker or "convergence has been achieved" not in final or "JOB DONE" not in final
            or "convergence NOT achieved" in final or "Dudarev formulation" not in header
            or "Hubbard projectors: atomic" not in header):
        raise ValueError(f"{path} 不是已收敛的 atomic Dudarev 输出")
    params = re.findall(r"U\(Fe(\d+)-3d\)\s*=\s*(\S+)", header)
    ids = list(range(1, len(u)+1))
    if ([int(i) for i, _ in params] != ids
            or not np.allclose([float(v) for _, v in params], u, atol=5.1e-5, rtol=0)):
        raise ValueError(f"{path} 的原子编号或 U 与标签不一致")
    hub = re.findall(r"Hubbard energy\s*=\s*(\S+)\s+Ry", final)
    if len(hub) != 1 or not np.isclose(float(hub[0]), hub_ry, atol=1e-8, rtol=0):
        raise ValueError(f"{path} 的 Hubbard 能量与索引不匹配")
    parts = re.split(r"Tr\[ns\(\s*(\d+)\)\]", final)
    if [int(v) for v in parts[1::2]] != ids:
        raise ValueError(f"{path} 的最终占据矩阵缺失、重复或乱序")
    matrices = []
    for i, block in enumerate(parts[2::2], 1):
        spins = re.split(r"(?m)^\s*SPIN\s+(\d+)\s*$", block)
        if spins[1::2] != ["1", "2"]:
            raise ValueError(f"{path} Fe{i} 自旋通道不完整")
        for spin in spins[2::2]:
            tag = "occupation matrix ns (before diag.):"
            if spin.count(tag) != 1:
                raise ValueError(f"{path} Fe{i} 无法定位唯一占据矩阵")
            rows = spin.split(tag)[1].strip().splitlines()[:5]
            if len(rows) != 5 or any(len(row.split()) != 5 for row in rows):
                raise ValueError(f"{path} Fe{i} 矩阵维度错误")
            matrices.append([[float(v) for v in row.split()] for row in rows])
    return np.asarray(matrices).reshape(len(u), 2, 5, 5)


def collect(data, raw=None):
    """保留重标注数组的行顺序，通过原始编号跨过未收敛帧。"""
    raw = Path(raw) if raw else fe.ROOT / "atomic_data" / "atomic_data"
    for name, d in data.items():
        folder = raw / name / "set.000" / "hp_calc"
        occ = np.stack([read_frame(folder / f"frame_{idx:04d}" / "Fe.scf_new.out", u, e)
                        for idx, u, e in zip(d["ids"], d["U"], d["Ehub_ry"], strict=True)])
        d["occupation"] = occ
        d["X_mean"] = d["X"]
        d["X"] = dudarev_response(occ)
    return data


def export(output=None):
    """输出独立标签和逐帧质量记录，不把平均近似混入逐原子标签。"""
    dest = Path(output) if output else fe.OUTDIR / "qe"
    data = collect(fe.load())
    model, *_ = fe.fit_surrogate(data)
    summary, audit, atoms, frames = {}, [], [], []
    for name, d in data.items():
        folder = dest / name / "set.000"
        folder.mkdir(parents=True, exist_ok=True)
        x = d["X"]
        hub = d["Ehub_ry"] * fe.RY
        rebuilt = (x * d["U"]).sum(1)
        rel = np.abs(rebuilt - hub) / np.abs(hub)
        # 三位小数的矩阵存在舍入误差。仅标注复核，保留真实值，不强行缩放。
        for idx, ref, val, err in zip(d["ids"], hub, rebuilt, rel, strict=True):
            audit.append(dict(system=name, source_frame=int(idx), hub_eV=ref, reconstructed_eV=val,
                              relative_error=err, review=bool(err > 5e-4)))
        for key, value in (("dedu", x), ("occupation", d["occupation"]), ("source_frame", d["ids"])):
            np.save(folder / f"{key}.npy", value, allow_pickle=False)
        df, vir, _ = fe.corrections(d, model)
        df_old = fe.corrections(dict(d, X=d["X_mean"]), model)[0]
        rows = list(fe.force_rows(name, d, df))
        frames.extend(rows)
        atoms.extend(fe.atomic_rows(name, d, df))
        summary[name] = dict(n_frames=len(x), n_sites=x.size, mean_dedu=x.mean(),
                             mean_within_frame_sd=x.std(1).mean(),
                             mean_relative_error=rel.mean(), max_relative_error=rel.max(),
                             review_frames=d["ids"][rel > 5e-4].tolist(),
                             mean_dF_rms_eV_A=np.mean([r["dF_rms"] for r in rows]),
                             mean_dF_change_rms_eV_A=np.sqrt(((df - df_old)**2).sum(2).mean(1)).mean(),
                             stress=fe.stress_stats(d, vir))
    fe.write_csv("reconstruction.csv", audit, dest)
    fe.write_csv("per_atom.csv", atoms, dest)
    fe.write_csv("per_frame.csv", frames, dest)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
    return summary


if __name__ == "__main__":
    print(json.dumps(export(), indent=2))
