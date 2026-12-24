# SPDX-License-Identifier: LGPL-3.0-or-later
"""Plot work residuals and per-atom changes in force magnitude."""

from __future__ import (
    annotations,
)

import argparse
import csv
import json
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

if TYPE_CHECKING:
    from matplotlib.figure import (
        Figure,
    )

    from .run_tests import (
        Record,
    )

RED, BLUE, TEAL = "#c84923", "#1466b8", "#007369"


def load_rows(path: Path) -> list[dict[str, str]]:
    """Read a table exported by the reference analysis."""
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def values(rows: list[Record], field: str) -> np.ndarray:
    return np.array([float(row[field]) for row in rows])


def save(fig: Figure, folder: Path, name: str) -> None:
    """Export raster and vector copies of one figure."""
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=300)


def overview(summary: Record, pairs: list[Record], folder: Path) -> None:
    """Compare work from model forces and changes in the U labels separately."""
    from matplotlib.figure import (
        Figure,
    )

    systems = summary["work_balance"]
    fig = Figure(figsize=(6.5 * len(systems), 5), layout="constrained")
    axes = fig.subplots(1, len(systems), sharey=True, squeeze=False)[0]
    fig.suptitle("Energy and force consistency across successive frames", fontsize=17)
    series = (
        ("before_eV", "Fixed U", RED, "o", 25),
        ("model_eV", "Model force", TEAL, "o", 10),
        ("after_eV", "Label change", BLUE, "D", 14),
    )
    for axis, (name, stats) in zip(axes, systems.items(), strict=True):
        rows = [row for row in pairs if row["sys"] == name]
        indices = values(rows, "pair")
        axis.axhline(0, color="#869da8", lw=1)
        for row in rows:
            if row["gap"] == "True":
                index = int(row["pair"])
                axis.axvspan(index - 0.5, index + 0.5, color="#f4ce77", alpha=0.6)
        for field, label, color, marker, size in series:
            residual = values(rows, field)
            rms = np.sqrt(np.mean(residual**2))
            axis.scatter(
                indices,
                residual,
                s=size,
                c=color,
                marker=marker,
                linewidths=0,
                label=f"{label}   {rms:.4f} eV",
            )
        axis.set_title(f"{name}   /   {stats['n_pairs']} pairs")
        axis.set_xlabel("Pair index (shading marks a gap in source frames)")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(title="Residual RMS", loc="upper right", fontsize=9)
    axes[0].set_ylabel("Energy residual (eV)")
    save(fig, folder, "residual_pairs")


def force_effect(summary: Record, atoms: list[Record], folder: Path) -> None:
    """Plot the relative correction and the signed change in force magnitude."""
    from matplotlib.figure import (
        Figure,
    )

    systems = summary["force"]
    fig = Figure(figsize=(6.5 * len(systems), 7.5), layout="constrained")
    axes = fig.subplots(2, len(systems), sharey="row", sharex="col", squeeze=False)
    fig.suptitle(
        r"Force correction   $\Delta F_a=-\sum_i X_i\,\partial U_i/\partial R_a$",
        fontsize=17,
    )
    # A common symmetric scale preserves the sign across all systems.
    span = max(0.02, 0.02 * np.ceil(np.abs(values(atoms, "norm_change")).max() / 0.02))
    for column, (name, frames) in enumerate(systems.items()):
        axis, heat = axes[:, column]
        ratio = 100 * np.array(
            [np.nan if row["ratio"] is None else row["ratio"] for row in frames]
        )
        indices = np.arange(1, len(frames) + 1)
        axis.fill_between(indices, ratio, color="#daefeb")
        axis.plot(indices, ratio, color=TEAL, lw=1, marker="o", ms=3)
        if np.isfinite(ratio).any():
            mean = np.nanmean(ratio)
            axis.axhline(
                mean, color="#122d40", ls="--", lw=1, label=f"Mean {mean:.1f}%"
            )
        delta = values(frames, "dF_rms").mean()
        base = values(frames, "F_rms").mean()
        axis.set_title(f"{name}   /   Mean RMS   {delta:.4f} vs {base:.4f} eV/Å")
        axis.grid(axis="y", alpha=0.25)
        if np.isfinite(ratio).any():
            axis.legend()
        group = [row for row in atoms if row["sys"] == name]
        change = values(group, "norm_change").reshape(len(frames), -1).T
        count = len(change)
        image = heat.imshow(
            change,
            cmap="RdBu_r",
            vmin=-span,
            vmax=span,
            aspect="auto",
            interpolation="nearest",
            extent=(0.5, len(frames) + 0.5, count + 0.5, 0.5),
        )
        heat.set_title(
            f"Force magnitude increased in {(change > 0).mean():.1%} of samples"
        )
        heat.set_xlabel("Frame index")
    axes[0, 0].set_ylabel(r"RMS($\Delta F$) / RMS($F$) (%)")
    axes[1, 0].set_ylabel("Atom index")
    fig.colorbar(
        image,
        ax=axes[1, :].tolist(),
        orientation="horizontal",
        shrink=0.65,
        label=r"$|F+\Delta F|-|F|$ (eV/Å)",
    )
    save(fig, folder, "force_effect")


def render(folder: Path) -> None:
    """Render both figures without fitting a new model."""
    summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    overview(summary, load_rows(folder / "per_pair.csv"), folder)
    force_effect(summary, load_rows(folder / "per_atom.csv"), folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
