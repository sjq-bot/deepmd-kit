# SPDX-License-Identifier: LGPL-3.0-or-later
"""Extract collinear Dudarev Fe 3d responses from Quantum ESPRESSO."""

from __future__ import (
    annotations,
)

import json
import re
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from . import run_tests as fe

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from numpy.typing import (
        ArrayLike,
    )


def dudarev_response(occupation: ArrayLike) -> np.ndarray:
    """Return spin-summed responses for (..., 2, 5, 5) occupations."""
    if np.iscomplexobj(occupation):
        raise ValueError("Expected real occupation matrices.")
    matrices = np.asarray(occupation, dtype=np.float64)
    if matrices.shape[-3:] != (2, 5, 5) or not np.isfinite(matrices).all():
        raise ValueError("Expected finite occupations with shape (..., 2, 5, 5).")
    if not np.allclose(matrices, matrices.swapaxes(-1, -2), atol=1e-8, rtol=0):
        raise ValueError("Occupation matrices must be symmetric.")
    # The matrix product retains the off-diagonal terms in Tr(n - n^2).
    return 0.5 * np.trace(matrices - matrices @ matrices, axis1=-2, axis2=-1).sum(
        axis=-1
    )


def read_frame(path: str | Path, uparam: ArrayLike, hub_ry: float) -> np.ndarray:
    """Validate labels and read the final converged occupation matrices."""
    uparam = np.asarray(uparam, dtype=float).reshape(-1)
    text = Path(path).read_text(encoding="utf8", errors="replace")
    header, marker, final = text.rpartition("End of self-consistent calculation")
    if (
        not marker
        or "convergence has been achieved" not in final
        or "JOB DONE" not in final
        or "convergence NOT achieved" in final
        or "Dudarev formulation" not in header
        or "Hubbard projectors: atomic" not in header
    ):
        raise ValueError(f"Expected a converged atomic Dudarev calculation in {path}.")
    params = re.findall(r"U\(Fe(\d+)-3d\)\s*=\s*(\S+)", header)
    ids = list(range(1, len(uparam) + 1))
    if [int(site) for site, _ in params] != ids or not np.allclose(
        [float(value) for _, value in params], uparam, atol=5.1e-5, rtol=0
    ):
        raise ValueError(f"Atom IDs or U labels do not match {path}.")
    hub = re.findall(r"Hubbard energy\s*=\s*(\S+)\s+Ry", final)
    if len(hub) != 1 or not np.isclose(float(hub[0]), hub_ry, atol=1e-8, rtol=0):
        raise ValueError(f"Hubbard energy mismatch in {path}.")
    parts = re.split(r"Tr\[ns\(\s*(\d+)\)\]", final)
    if [int(value) for value in parts[1::2]] != ids:
        raise ValueError(f"Missing or unordered final occupations in {path}.")
    matrices = []
    for site, block in enumerate(parts[2::2], 1):
        spins = re.split(r"(?m)^\s*SPIN\s+(\d+)\s*$", block)
        if spins[1::2] != ["1", "2"]:
            raise ValueError(f"Incomplete spin data for Fe{site} in {path}.")
        for spin in spins[2::2]:
            tag = "occupation matrix ns (before diag.):"
            if spin.count(tag) != 1:
                raise ValueError(
                    f"Expected one occupation block for Fe{site} in {path}."
                )
            rows = spin.split(tag)[1].strip().splitlines()[:5]
            if len(rows) != 5 or any(len(row.split()) != 5 for row in rows):
                raise ValueError(f"Invalid occupation shape for Fe{site} in {path}.")
            matrices.append([[float(value) for value in row.split()] for row in rows])
    return np.asarray(matrices).reshape(len(uparam), 2, 5, 5)


def collect(data: fe.Dataset, source: Callable[[str, int], Path]) -> fe.Dataset:
    """Return site responses in array order using the source frame IDs."""
    result = {}
    for name, system in data.items():
        frame_data = system.copy()
        result[name] = frame_data
        occ = np.stack(
            [
                read_frame(source(name, int(idx)), uparam, energy_ry)
                for idx, uparam, energy_ry in zip(
                    frame_data["ids"],
                    frame_data["U"],
                    frame_data["Ehub_ry"],
                    strict=True,
                )
            ]
        )
        frame_data["occupation"] = occ
        frame_data["X_mean"] = frame_data["X"]
        frame_data["X"] = dudarev_response(occ)
    return result


def export(data: fe.Dataset, output: Path) -> fe.Record:
    """Save site labels, reconstruction errors and radial force statistics."""
    dest = output
    dest.mkdir(parents=True, exist_ok=True)
    model, *_ = fe.fit_surrogate(data)
    summary, audit, atoms, frames = {}, [], [], []
    for name, frame_data in data.items():
        folder = dest / name / "set.000"
        folder.mkdir(parents=True, exist_ok=True)
        response = frame_data["X"]
        hub = frame_data["Ehub_ry"] * fe.RY
        rebuilt = (response * frame_data["U"]).sum(1)
        rel = np.abs(rebuilt - hub) / np.maximum(np.abs(hub), np.finfo(float).eps)

        # Report rounding errors in printed occupations without rescaling labels.
        for idx, ref, val, err in zip(
            frame_data["ids"], hub, rebuilt, rel, strict=True
        ):
            audit.append(
                {
                    "system": name,
                    "source_frame": int(idx),
                    "hub_eV": ref,
                    "reconstructed_eV": val,
                    "relative_error": err,
                    "review": bool(err > 5e-4),
                }
            )
        for key, value in (
            ("dedu", response),
            ("occupation", frame_data["occupation"]),
            ("source_frame", frame_data["ids"]),
        ):
            np.save(folder / f"{key}.npy", value, allow_pickle=False)
        df, vir, _ = fe.corrections(frame_data, model)
        df_old = fe.corrections({**frame_data, "X": frame_data["X_mean"]}, model)[0]
        rows = list(fe.force_rows(name, frame_data, df))
        frames.extend(rows)
        atoms.extend(fe.atomic_rows(name, frame_data, df))
        summary[name] = {
            "n_frames": len(response),
            "n_sites": response.size,
            "mean_dedu": response.mean(),
            "mean_within_frame_sd": response.std(1).mean(),
            "mean_relative_error": rel.mean(),
            "max_relative_error": rel.max(),
            "review_frames": frame_data["ids"][rel > 5e-4].tolist(),
            "mean_dF_rms_eV_A": np.mean([record["dF_rms"] for record in rows]),
            "mean_dF_change_rms_eV_A": np.sqrt(
                ((df - df_old) ** 2).sum(2).mean(1)
            ).mean(),
            "stress": fe.stress_stats(frame_data, vir),
        }
    fe.write_csv("reconstruction.csv", audit, dest)
    fe.write_csv("per_atom.csv", atoms, dest)
    fe.write_csv("per_frame.csv", frames, dest)
    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf8"
    )
    return summary


def main() -> None:
    """Resolve QE files from a template containing {system} and {frame}."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output-name", help="Select a QE filename in the index.")
    parser.add_argument("template", help="QE path with {system} and {frame} fields")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    def source(system: str, frame: int) -> Path:
        return Path(args.template.format(system=system, frame=frame))

    export(
        collect(
            fe.load(args.index, args.dataset, output_name=args.output_name), source
        ),
        args.output,
    )


if __name__ == "__main__":
    main()
