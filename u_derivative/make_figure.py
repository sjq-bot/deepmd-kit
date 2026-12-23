"""读取 results 的数值表重绘两张中文图。无需重新拟合模型。"""
import csv
import json
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np

OUT = Path(__file__).resolve().parent / "results"
INK, MUTED, GRID = "#122d40", "#466074", "#d9e3e8"
RED, BLUE, TEAL = "#c84923", "#1466b8", "#007369"


def load_rows(file):
    with (OUT / file).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def values(rows, field):
    return np.array([float(r[field]) for r in rows])


def save(fig, name):
    fig.canvas.draw()
    # 安装了排版检查工具时，导出前核对实际绘图区边界。常规重绘只需 Matplotlib。
    if os.getenv("DEEP_U_QA"):
        from audit_panel_alignment import require_matplotlib_panel_alignment
        folder = Path(os.environ["DEEP_U_QA"])
        folder.mkdir(exist_ok=True, parents=True)
        require_matplotlib_panel_alignment(fig, json_out=folder / f"{name}.alignment.json", strict=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.svg")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


def label(fig, x, y, text, size=12, color=INK, bold=False, align="left"):
    fig.text(x, y, text, ha=align, va="center", fontsize=size, color=color,
             weight="bold" if bold else "normal")


def rule(fig, y):
    fig.add_artist(Line2D([.055, .965], [y, y], transform=fig.transFigure, color=GRID, lw=1))


def overview(summary, pairs):
    """固定 U 做功与 ΔU 记账共享同一纵轴。模型附加力单列核对，避免混淆。"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    fig.subplots_adjust(left=.082, right=.965, top=.749, bottom=.405, wspace=.17)
    label(fig, .055, .932, "Fe  |  逐帧能量残差与 Hubbard U 的变化", 22, bold=True)
    label(fig, .055, .86, f"{len(pairs)} 对相邻有效帧", 13, MUTED)
    label(fig, .285, .86, r"●   固定 U 力做功   $\Delta E + W$", 13, RED, True)
    label(fig, .60, .86, r"◆   计入标签变化   $\Delta E + W - \sum_i X_i\Delta U_i$", 13, BLUE, True)
    limit = max(abs(values(pairs, c)).max() for c in ("before_eV", "after_eV")) * 1.09
    columns = [.063, .252, .438, .621, .813]
    for x, text in zip(columns, ("温度", "固定 U", "加模型附加力", "计入标签 ΔU", "均方降幅¹")):
        label(fig, x, .255, text, 12, MUTED, True)
    rule(fig, .298)
    for j, (ax, name) in enumerate(zip(axes, summary["work_balance"])):
        rows = [p for p in pairs if p["sys"] == name]
        temp = name.split("-")[1][:-1] + " K"
        stat = summary["work_balance"][name]
        x = values(rows, "pair")
        ax.set_title(f"{'ab'[j]}    {temp}    /    {len(rows)} 对", loc="left", pad=12, weight="bold")
        ax.set_title(f"残差 RMS 缩小 {stat['resid_without']/stat['resid_with']:.1f} 倍", loc="right",
                     fontsize=12, color=BLUE, pad=12)
        ax.axhline(0, color="#869da8", lw=1)
        for k, row in enumerate(rows):
            if row["gap"] == "True":
                ax.axvspan(x[k]-.55, x[k]+.55, color="#f4ce77", alpha=.75, lw=0)
        ax.scatter(x, values(rows, "before_eV"), s=24, c=RED, linewidths=0, zorder=2)
        ax.scatter(x, values(rows, "after_eV"), s=18, c=BLUE, marker="D", edgecolors="white",
                   linewidths=.35, zorder=3)
        ax.set(ylim=(-limit, limit), xlim=(0, len(x)+1), xticks=[1, 15, 30, 45, 60, 75],
               xlabel="帧对序号", ylabel="残差 (eV)" if j == 0 else "")
        ax.grid(axis="y", color=GRID, lw=.65)
        cells = [temp, *(f"{stat[key]:.4f} eV" for key in ("resid_without", "resid_model", "resid_with")),
                 f"{stat['var_explained']:.1%}"]
        for pos, text, color in zip(columns, cells, (INK, RED, TEAL, BLUE, BLUE)):
            label(fig, pos, .194-.059*j, text, 14, color, True)
    rule(fig, .092)
    gap = next((p for p in pairs if p["gap"] == "True"), None)
    note = "¹ 表中残差为 RMS。均方降幅比较固定 U 与计入标签 ΔU 两列。"
    if gap:
        note += f"黄色标记为跨帧对 {int(gap['start']):04d} → {int(gap['end']):04d}。"
    label(fig, .055, .047, note, 11, MUTED)
    save(fig, "residual_pairs")


def force_effect(summary, atoms):
    """上排比较矢量修正相对量，下排显示合力模长的有符号变化。"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.subplots_adjust(left=.082, right=.965, bottom=.222, top=.785, hspace=.58, wspace=.17)
    label(fig, .055, .938, "Fe  |  局域 U 模型对原子力的修正", 22, bold=True)
    label(fig, .94, .935, r"$\Delta \mathbf{F}_a=-\sum_i X_i\,\partial U_i/\partial \mathbf{R}_a$", 19, TEAL, align="right")
    label(fig, .055, .874, "上排比较附加力与固定 U 力的均方根。下排每格对应一个 Fe 原子，显示加入附加力后合力模长的变化。", 12, MUTED)
    # 共用对称色标，零点为白色，保留所有原子与全部极值。
    changes = values(atoms, "norm_change")
    span = .02 * np.ceil(np.max(np.abs(changes)) / .02)
    cmap = LinearSegmentedColormap.from_list("force", ["#123f7a", "#75b2e3", "#fbfbf8", "#ef965b", "#a32712"])
    norm = TwoSlopeNorm(0, vmin=-span, vmax=span)
    ymax = np.ceil(max(row["ratio"]*100 for group in summary["force"].values() for row in group))
    for j, (name, frames) in enumerate(summary["force"].items()):
        temp = name.split("-")[1][:-1] + " K"
        ax, heat = axes[:, j]
        ratio = values(frames, "ratio") * 100
        idx = np.arange(len(frames)) + 1
        ax.fill_between(idx, ratio, color="#daefeb")
        ax.plot(idx, ratio, color=TEAL, lw=1.1, marker="o", ms=3.4)
        ax.axhline(ratio.mean(), color=INK, ls=(0, (4, 3)), lw=1.2)
        ax.set_title(f"{'ab'[j]}    {temp}    /    {len(idx)} 帧", loc="left", weight="bold", pad=12)
        ax.set_title(f"平均占比 {ratio.mean():.1f}%", loc="right", color=TEAL, pad=12, weight="bold")
        ax.set(ylim=(0, ymax), ylabel="附加力占比 (%)" if not j else "")
        ax.grid(axis="y", color=GRID, lw=.65)
        group = [row for row in atoms if row["sys"] == name]
        n = len(group) // len(frames)
        change = values(group, "norm_change").reshape(len(frames), n).T
        im = heat.imshow(change, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest",
                         extent=(.5, len(idx)+.5, n+.5, .5))
        heat.set_title(f"{'cd'[j]}    {temp}    /    合力模长变化", loc="left", weight="bold", pad=12)
        heat.set_title(f"{(change>0).mean():.1%} 的样本增强", loc="right", color=RED, pad=12, weight="bold")
        heat.set(yticks=[1, 4, 8, 12, 16], ylabel="Fe 原子编号" if not j else "", xlabel="有效帧序号")
        for panel in (ax, heat):
            panel.set(xlim=(.5, len(idx)+.5), xticks=[1, 15, 30, 45, 60, 75])
        label(fig, ax.get_position().x0, .514,
              f"附加力 RMS  {values(frames,'dF_rms').mean():.4f} eV/Å     ·     固定 U 力 RMS  {values(frames,'F_rms').mean():.4f} eV/Å",
              12, TEAL, True)
    cax = fig.add_axes([.33, .121, .36, .015])
    cax.set_in_layout(False)
    bar = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=np.linspace(-span, span, 5))
    bar.outline.set_visible(False)
    label(fig, .297, .128, "合力减弱", 12, BLUE, True, "right")
    label(fig, .72, .128, "合力增强    (eV/Å)", 12, RED, True)
    label(fig, .055, .036, "虚线为逐帧占比的均值。热图计算 |F + ΔF| − |F|，保留正负号。两组使用相同色标，帧序号按重标注数据从 1 开始。", 11, MUTED)
    save(fig, "force_effect")


def main():
    mpl.rcParams.update({"font.family": "sans-serif", "svg.fonttype": "none",
                         "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "Arial", "DejaVu Sans"],
                         "font.size": 11, "axes.titlesize": 13, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "text.color": INK, "axes.edgecolor": "#b5c6cf", "axes.labelcolor": INK,
                         "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED})
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf8"))
    overview(summary, load_rows("per_pair.csv"))
    force_effect(summary, load_rows("per_atom.csv"))


if __name__ == "__main__":
    main()
