# SPDX-License-Identifier: LGPL-3.0-or-later
"""Analyze Hubbard U work, force and pressure contributions."""

from __future__ import (
    annotations,
)

import argparse
import csv
import json
import operator
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from . import (
    ucorr,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Sequence,
    )

    from .deepmd_bridge import (
        DeepU,
    )

System = dict[str, np.ndarray]
Dataset = dict[str, System]
Record = dict[str, Any]
DensityUMap = ucorr.DensityUMap
force_correction = ucorr.force_correction
hubbard_slope = ucorr.hubbard_slope
virial_correction = ucorr.virial_correction

RY = ucorr.RY_TO_EV
EV_A3_TO_KBAR = 1602.17662


def load(index: Path, dataset: Path, *, output_name: str | None = None) -> Dataset:
    """Align converged QE records and DeePMD arrays by source frame number.

    Parameters
    ----------
    index : Path
        JSON with an outputs mapping keyed by system/frame_number/file.
    dataset : Path
        Directory of DeePMD systems. Each system must have one array set.
    output_name : str, optional
        Select one output filename when multiple calculations share a frame.

    Returns
    -------
    dict
        Arrays grouped by system name with validated energies and source IDs.
    """
    outputs = json.loads(index.read_text(encoding="utf8"))["outputs"]
    data = {}
    systems = dict.fromkeys(key.split("/")[0] for key in outputs)
    paths = {path.name: path for path in dataset.iterdir() if path.is_dir()}
    for system in (paths[key] for key in systems if key in paths):
        sets = sorted(system.glob("set.*"))
        if not sets:
            continue
        if len(sets) != 1:
            raise ValueError(f"Expected one array set for {system.name}.")
        name = system.name
        path = sets[0]
        coord, box, uparam, energy, force, fp = (
            np.load(path / f"{key}.npy", allow_pickle=False)
            for key in ("coord", "box", "uparam", "energy", "force", "fparam")
        )
        energy = energy.reshape(-1)
        uparam = uparam.reshape(len(energy), -1)
        records = sorted(
            (
                (int(key.split("/")[1].rsplit("_", 1)[-1]), record)
                for key, record in outputs.items()
                if key.startswith(name + "/")
                and (output_name is None or key.rsplit("/", 1)[-1] == output_name)
                and record.get("has_binding_block")
                and record.get("converged")
            ),
            key=operator.itemgetter(0),
        )
        ids = np.array([idx for idx, _ in records])
        if len(np.unique(ids)) != len(records) or any(
            len(array) != len(ids) for array in (coord, box, uparam, energy, force, fp)
        ):
            raise ValueError(f"Frame IDs and array lengths do not agree for {name}.")

        reference = (
            np.array([record["e_free_binding_ry"] for _, record in records]) * RY
        )
        np.testing.assert_allclose(energy, reference, atol=2e-6, rtol=0, err_msg=name)
        hub = np.array([record["hubbard_energy"] for _, record in records])
        response = np.stack(
            [
                hubbard_slope(hub_energy, u_values)
                for hub_energy, u_values in zip(hub, uparam, strict=True)
            ]
        )
        box = box.reshape(-1, 3, 3)
        data[name] = {
            "R": coord.reshape(*uparam.shape, 3),
            "box": box,
            "U": uparam,
            "E": energy,
            "F": force.reshape(*uparam.shape, 3),
            "ids": ids,
            "fparam": fp,
            "Ehub_ry": hub,
            "X": response,
            "V": np.abs(np.linalg.det(box)),
            "P_kbar": np.array([record["pressure_kbar"] for _, record in records]),
        }
    if not data:
        raise ValueError("No DeePMD systems found.")
    return data


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def mic_disp(initial: np.ndarray, final: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Wrap displacements using the initial cell of each pair."""
    dr = final - initial
    return dr - np.rint(dr @ np.linalg.inv(box)) @ box


def calibrate_response(data: Dataset) -> Record:
    """Summarize per-site and total energy responses."""
    res = {}
    for sysname, system_data in data.items():
        response = system_data["X"]
        res[sysname] = {
            "X_per_atom_mean": float(response.mean()),
            "X_per_atom_sd": float(response.std()),
            "X_total_mean": float(response.sum(1).mean()),
            "X_total_sd": float(response.sum(1).std()),
            "Ehub_eV": float(system_data["Ehub_ry"].mean() * RY),
            "sumU_eV": float(system_data["U"].sum(1).mean()),
        }
    return res


def energy_channel(data: Dataset) -> Record:
    """Estimate the energy contribution using a system-wide mean response."""
    res = {}
    for sysname, system_data in data.items():
        response = system_data["X"]
        xbar = float(response.mean())
        phi = xbar * system_data["U"].sum(1)
        e_geom = system_data["E"] - phi

        design = np.c_[
            np.ones(len(system_data["E"])), system_data["V"], system_data["U"].sum(1)
        ]
        coef, *_ = np.linalg.lstsq(design, system_data["E"], rcond=None)
        res[sysname] = {
            "Xbar": xbar,
            "dE_dsumU_reg": float(coef[2]),
            "E_sd": float(system_data["E"].std()),
            "Phi_sd": float(phi.std()),
            "Phi_range": float(phi.max() - phi.min()),
            "E_geom_sd": float(e_geom.std()),
            "corr_E_Phi": float(np.corrcoef(system_data["E"], phi)[0, 1]),
            "r2_E_phi": float(np.corrcoef(system_data["E"], phi)[0, 1] ** 2),
        }
    return res


def pair_terms(system_data: System, delta_force: np.ndarray | None = None) -> System:
    """Compare force work and label changes using the same frame pairs."""
    dr = mic_disp(system_data["R"][:-1], system_data["R"][1:], system_data["box"][:-1])

    def work(force: np.ndarray) -> np.ndarray:
        return np.einsum("fai,fai->f", (force[:-1] + force[1:]) / 2, dr)

    delta_energy = np.diff(system_data["E"])
    work_ev = work(system_data["F"])

    # Use the left endpoint response. Label changes include frame offsets.
    phi = np.einsum(
        "fi,fi->f", system_data["X"][:-1], np.diff(system_data["U"], axis=0)
    )
    left, right = system_data["ids"][:-1], system_data["ids"][1:]
    terms = {
        "start": left,
        "end": right,
        "gap": right - left > 1,
        "dR_A": np.linalg.norm(dr, axis=(1, 2)),
        "dE_eV": delta_energy,
        "W_eV": work_ev,
        "dPhi_eV": phi,
        "before_eV": delta_energy + work_ev,
        "after_eV": delta_energy + work_ev - phi,
    }
    if delta_force is not None:
        # The model force already includes the minus sign. Do not subtract phi again.
        terms["dW_model_eV"] = work(delta_force)
        terms["model_eV"] = delta_energy + work_ev + terms["dW_model_eV"]
    return terms


def balance_stats(terms: System) -> Record:
    """Report the residuals from labels and model work independently."""
    r0, r1, phi = terms["before_eV"], terms["after_eV"], terms["dPhi_eV"]
    result = {
        "n_pairs": len(r0),
        "dE_rms": rms(terms["dE_eV"]),
        "W_rms": rms(terms["W_eV"]),
        "dPhi_rms": rms(phi),
        "dR_rms": float(terms["dR_A"].mean()),
        "resid_without": rms(r0),
        "resid_with": rms(r1),
        "var_explained": 1 - (rms(r1) / rms(r0)) ** 2,
        "corr_resid_dPhi": float(np.corrcoef(r0, phi)[0, 1]),
        "fitted_slope": float(np.polyfit(phi, r0, 1)[0]),
        "force_equiv_component": rms(phi) / rms(terms["dR_A"]),
    }
    if "model_eV" in terms:
        result.update(
            resid_model=rms(terms["model_eV"]), model_work_rms=rms(terms["dW_model_eV"])
        )
    return result


def work_balance(data: Dataset) -> Record:
    return {
        name: balance_stats(pair_terms(system_data))
        for name, system_data in data.items()
    }


def fit_surrogate(
    data: Dataset,
    ridge: float = 1e-8,
    fixed_effects: bool = True,
    sigmas: Sequence[float] | None = None,
) -> tuple[DensityUMap, list[System], float, float]:
    """Fit a radial reference and evaluate centered leave-one-frame-out errors."""
    frames = [
        {"R": position, "box": cell, "U": u_values}
        for system_data in data.values()
        for position, cell, u_values in zip(
            system_data["R"], system_data["box"], system_data["U"], strict=True
        )
    ]
    kw = {} if sigmas is None else {"sigmas": sigmas}
    model = DensityUMap(ridge=ridge, fixed_effects=fixed_effects, **kw).fit(
        frames, leave_one_out=True
    )
    target = np.concatenate([frame["U"] - frame["U"].mean() for frame in frames])
    error = rms(target - model.loo_centered_)
    return model, frames, 1 - (error / rms(target)) ** 2, error


def corrections(
    system_data: System, model: DensityUMap
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compare radial forces against the full Jacobian contraction."""
    delta, virial, j_rms = [], [], []
    for coord, box, response in zip(
        system_data["R"], system_data["box"], system_data["X"], strict=True
    ):
        first, second, distance, direction, gi, gj = model.pair_slopes(coord, box)
        jacobian = ucorr.jacobian_from_pairs(
            len(coord), first, second, direction, gi, gj
        )

        # Entry [i, a, k] gives the change in U_i as atom a moves along k.
        df = -np.einsum("i,iak->ak", response, jacobian)
        pair = force_correction(len(coord), response, first, second, direction, gi, gj)
        np.testing.assert_allclose(df, pair, atol=1e-12, rtol=0)
        np.testing.assert_allclose(df.sum(0), 0, atol=1e-12)
        delta.append(df)
        virial.append(
            virial_correction(first, second, distance, direction, gi, gj, response)
        )
        j_rms.append(rms(jacobian))
    return np.array(delta), np.array(virial), np.array(j_rms)


def force_rows(name: str, system_data: System, delta: np.ndarray) -> Iterator[Record]:
    """Yield per-frame force statistics, with a null ratio for zero base force."""
    for k, (idx, base_force, df) in enumerate(
        zip(system_data["ids"], system_data["F"], delta, strict=True)
    ):
        norms = np.linalg.norm(df, axis=1)
        base = rms(np.linalg.norm(base_force, axis=1))
        yield {
            "sys": name,
            "frame": k,
            "dF_rms": rms(norms),
            "dF_max": norms.max(),
            "F_rms": base,
            "ratio": rms(norms) / base if base else None,
            "net_force": ucorr.check_translation(df),
            "source_frame": int(idx),
        }


def atomic_rows(name: str, system_data: System, delta: np.ndarray) -> Iterator[Record]:
    """Yield vectors and signed changes in force magnitude."""
    for k, idx in enumerate(system_data["ids"]):
        for atom, (base_force, df) in enumerate(
            zip(system_data["F"][k], delta[k], strict=True)
        ):
            row = {
                "sys": name,
                "frame": k,
                "source_frame": idx,
                "atom": atom + 1,
                "U_eV": system_data["U"][k, atom],
                "X": system_data["X"][k, atom],
            }
            for label, vec in (
                ("F", base_force),
                ("dF", df),
                ("total", base_force + df),
            ):
                row.update(
                    {
                        f"{label}_{axis}": value
                        for axis, value in zip("xyz", vec, strict=True)
                    }
                )
                row[label + "_norm"] = np.linalg.norm(vec)
            row["norm_change"] = row["total_norm"] - row["F_norm"]
            yield row


def stress_stats(system_data: System, virial: np.ndarray) -> Record:
    """Use volume-weighted stress and positive pressure for compression."""
    sig = -virial.mean(0) / system_data["V"].mean() * EV_A3_TO_KBAR
    return {
        "sigma_iso_kbar": -np.trace(sig) / 3,
        "sigma_component_kbar": np.abs(np.diag(sig)).mean(),
        "dft_pressure_mean_kbar": system_data["P_kbar"].mean(),
        "kbar_per_eV_A3_per_atom": system_data["X"].sum(1).mean() * EV_A3_TO_KBAR,
    }


def validation(data: Dataset, model: DensityUMap) -> Record:
    """Check force, strain and symmetry on the first structure."""
    system_data = next(iter(data.values()))
    response = system_data["X"][0]
    coord, box = system_data["R"][0], system_data["box"][0]
    fd_err, errs = ucorr.finite_difference_check(coord, box, response, model)
    vfd_err, virial, virial_fd = ucorr.strain_fd_check(coord, box, response, model)
    first, second, _, rhat, gi, gj = model.pair_slopes(coord, box)
    delta_force = force_correction(len(coord), response, first, second, rhat, gi, gj)
    return {
        "fd_max_rel_err": float(fd_err),
        "fd_errs": [float(e) for e in errs],
        "net_force": ucorr.check_translation(delta_force),
        "rotation_err": ucorr.rotate_check(coord, box, response, model),
        "strain_fd_rel_err": float(vfd_err),
        "virial_analytic": [float(x) for x in virial.ravel()],
        "virial_fd": [float(x) for x in virial_fd.ravel()],
        "force_scale": float(np.sqrt((delta_force**2).sum(1).mean())),
    }


def write_csv(name: str, rows: list[Record], folder: Path) -> None:
    """Write records with a shared field order."""
    with (folder / name).open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_fe(
    model: DeepU, data: Dataset, output: Path, *, batch_size: int = 8
) -> Record:
    """Evaluate an atomic DeepU model against frames with site responses."""
    import torch

    if (
        model.mode != "atomic"
        or model.training
        or model.mlu.training
        or model.energy_model.training
    ):
        raise ValueError("Use atomic U and evaluation mode for both models.")
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    type_id = list(model.energy_model.get_type_map()).index("Fe")
    param = next(model.energy_model.parameters())
    frames, atoms, stats = [], [], {}
    for name, system_data in data.items():
        batches = []
        for start in range(0, len(system_data["R"]), batch_size):
            sl = slice(start, start + batch_size)
            position, cell, temperatures, u_values = (
                torch.as_tensor(
                    system_data[k][sl], device=param.device, dtype=param.dtype
                )
                for k in ("R", "box", "fparam", "U")
            )
            types = torch.full(
                u_values.shape, type_id, device=position.device, dtype=torch.long
            )

            # Only the fixed-U path is comparable to fixed-U reference forces.
            fixed = model(position, types, cell, fparam=temperatures, uparam=u_values)
            pred = model(position, types, cell, fparam=temperatures)
            fields = (
                pred["uparam"].squeeze(-1),
                pred["dE_dU"].squeeze(-1),
                pred["force_fixed_u"],
                pred["force_u"],
                pred["virial_u"],
                fixed["force"],
                fixed["energy"],
                fixed["dE_dU"].squeeze(-1),
            )
            batches.append([x.detach().cpu().numpy() for x in fields])
        uparam, response, force, df, dw, ref_force, ref_energy, ref_x = [
            np.concatenate(parts) for parts in zip(*batches, strict=True)
        ]
        actual = {"ids": system_data["ids"], "F": force, "U": uparam, "X": response}
        frames.extend(force_rows(name, actual, df))
        atoms.extend(atomic_rows(name, actual, df))
        stats[name] = {
            "n_frames": len(uparam),
            "fixed_label_dedu_rmse": rms(ref_x - system_data["X"]),
            "U_rmse_eV": rms(uparam - system_data["U"]),
            "fixed_label_force_component_rmse_eV_A": rms(ref_force - system_data["F"]),
            "fixed_label_energy_rmse_eV_cell": rms(
                ref_energy.reshape(-1) - system_data["E"]
            ),
            "force_u_vector_rms_eV_A": rms(np.linalg.norm(df, axis=-1)),
            "virial_u_component_rms_eV": rms(dw),
        }
    output.mkdir(parents=True, exist_ok=True)
    write_csv("per_atom.csv", atoms, output)
    write_csv("per_frame.csv", frames, output)
    (output / "metrics.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False), encoding="utf8"
    )
    return stats


def analyze(data: Dataset, output: Path) -> Record:
    """Write reference work, force, and stress diagnostics for each system."""
    model, _, r2, rmse = fit_surrogate(data)
    result = {
        "X_calibration": calibrate_response(data),
        "energy_channel": energy_channel(data),
        "surrogate": {
            "r2_within_frame": r2,
            "rmse_eV": rmse,
            "coef": model.coef_.tolist(),
            "sigmas": model.sigmas,
            "rcut": model.rcut,
            "ridge": model.ridge,
        },
        "work_balance": {},
        "force": {},
        "stress": {},
        "validation": validation(data, model),
    }
    atoms, pairs = [], []
    for name, system_data in data.items():
        df, virial, j_rms = corrections(system_data, model)
        terms = pair_terms(system_data, df)
        stats = balance_stats(terms)
        result["work_balance"][name] = stats
        result["stress"][name] = stress_stats(system_data, virial)
        rows = list(force_rows(name, system_data, df))
        result["force"][name] = rows
        atoms.extend(atomic_rows(name, system_data, df))
        pairs.extend(
            dict(sys=name, pair=k + 1, **dict(zip(terms, values, strict=True)))
            for k, values in enumerate(zip(*terms.values(), strict=True))
        )
        if name == next(iter(data)):
            sj = j_rms[::4].mean()
            sf = np.mean([row["dF_rms"] for row in rows[::4]])
            trajectory = rms(np.diff(system_data["U"], axis=0)) / rms(terms["dR_A"])
            result["scaling"] = {
                "sigma_traj": trajectory,
                "extrapolated_force": trajectory * sf / sj,
                "table": [
                    {
                        "alpha": factor,
                        "sigma_u": factor * sj,
                        "dF_rms": factor * sf,
                        "ratio": sf / sj,
                    }
                    for factor in (0.5, 1.0, 2.0, 4.0)
                ],
            }

    result["ridge_scan"] = []
    for ridge in (1e-10, 1e-8, 1e-6, 1e-4):
        alt, _, cv, _ = fit_surrogate(data, ridge=ridge)
        norms = [
            row["dF_rms"]
            for name, system_data in data.items()
            for row in force_rows(name, system_data, corrections(system_data, alt)[0])
        ]
        result["ridge_scan"].append(
            {"ridge": ridge, "cv_r2": cv, "dF_rms": np.mean(norms)}
        )
    output.mkdir(parents=True, exist_ok=True)
    write_csv(
        "per_frame.csv",
        [row for group in result["force"].values() for row in group],
        output,
    )
    write_csv("per_atom.csv", atoms, output)
    write_csv("per_pair.csv", pairs, output)
    for name, obj in (("summary", result), ("validation", result["validation"])):
        (output / f"{name}.json").write_text(
            json.dumps(obj, indent=2, allow_nan=False), encoding="utf8"
        )
    return result


def main() -> None:
    """Read explicit input paths and write reference tables and optional figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--output-name", help="Select a QE filename in the index.")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    analyze(load(args.index, args.dataset, output_name=args.output_name), args.output)
    if args.plot:
        from .make_figure import (
            render,
        )

        render(args.output)


if __name__ == "__main__":
    main()
