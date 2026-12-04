#!/usr/bin/env python3
"""Frozen SLSQP counterfactual evaluation across final temporal origins.

Origins:
  2018 -> 2019-2021
  2019 -> 2020-2022
  2020 -> 2021-2023
  2021 -> 2022-2024  (primary terminal holdout)

All recourse choices are frozen from development:
- models: NBEATSx, NHITS, TiDE, GRU
- one pre-frozen seed/model already used to train temporal checkpoints
- H=3
- kappa={0.125, 0.35, 0.65}
- target scale sigma fixed from the 1983-2014 development training panel
- lambda_s=0.25 and the same feasible decoder / catch-change bounds
- SLSQP, 8 deterministic starts, maxiter=200
- target tolerance 1e-6
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from focast import core

MODELS = ("NBEATSx", "NHITS", "TiDE", "GRU")
ORIGINS = (2018, 2019, 2020, 2021)
KAPPAS = (0.125, 0.35, 0.65)
N_STARTS = 8
SLSQP_MAXITER = 200


def save_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def scalarize_result(base: dict, rr: dict) -> dict:
    row = dict(base)
    for k, v in rr.items():
        if isinstance(v, np.ndarray):
            row[k] = json.dumps(v.astype(float).tolist())
        elif isinstance(v, (list, tuple, dict)):
            row[k] = json.dumps(v)
        elif isinstance(v, (np.bool_,)):
            row[k] = bool(v)
        elif isinstance(v, (np.integer,)):
            row[k] = int(v)
        elif isinstance(v, (np.floating,)):
            row[k] = float(v)
        else:
            row[k] = v
    return row


def summarize(g: pd.DataFrame) -> dict:
    valid = g[g["valid"] == True]  # noqa: E712
    return {
        "n_cases": int(len(g)),
        "n_valid": int(g["valid"].sum()),
        "validity_rate": float(g["valid"].mean()),
        "median_J_valid": float(valid["J"].median()) if len(valid) else np.nan,
        "median_intervention_valid": float(valid["lint"].median()) if len(valid) else np.nan,
        "median_smoothness_valid": float(valid["lsmooth"].median()) if len(valid) else np.nan,
        "median_forward_evals": float(g["n_forward_evals"].median()),
        "median_gradient_calls": float(g["n_gradient_calls"].median()),
        "median_wall_seconds": float(g["wall_seconds"].median()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--checkpoints",
        default="outputs/temporal_models",
    )
    p.add_argument("--selected-series", default="data/selected_series.csv")
    p.add_argument(
        "--sigma-source",
        default="outputs/development_models/origin_2014/training_panel.csv",
        help="Development-only 1983-2014 training panel used to freeze target scale.",
    )
    p.add_argument("--out", default="outputs/slsqp")
    p.add_argument("--n-starts", type=int, default=N_STARTS)
    p.add_argument("--slsqp-maxiter", type=int, default=SLSQP_MAXITER)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Implementation check: TiDE, origin 2018, first two selected series, medium target only.",
    )
    args = p.parse_args()

    from neuralforecast import NeuralForecast
    import neuralforecast

    if getattr(neuralforecast, "__version__", "") != "3.3.0":
        raise RuntimeError(
            f"Frozen pipeline requires neuralforecast==3.3.0; "
            f"found {getattr(neuralforecast, '__version__', 'unknown')}"
        )

    root = Path(args.checkpoints).resolve()
    selected_path = Path(args.selected_series).resolve()
    sigma_path = Path(args.sigma_source).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    selected = pd.read_csv(selected_path)
    selected_ids = selected["series_id"].astype(str).tolist()
    if len(selected_ids) != 8:
        raise ValueError(f"Expected 8 selected series, found {len(selected_ids)}")

    # Critical leakage guard: target scale remains the development-period scale.
    tr2014 = pd.read_csv(sigma_path)
    if int(tr2014["ds"].max()) != 2014:
        raise ValueError(
            f"Sigma source must be the development panel ending in 2014; "
            f"found max ds={tr2014['ds'].max()}"
        )
    sigma = tr2014.groupby("unique_id")["y"].std(ddof=1).to_dict()

    models = ("TiDE",) if args.smoke else MODELS
    origins = (2018,) if args.smoke else ORIGINS
    selected_run = selected_ids[:2] if args.smoke else selected_ids
    kappas_run = (0.35,) if args.smoke else KAPPAS
    n_starts = min(2, args.n_starts) if args.smoke else args.n_starts

    qa_rows = []
    contexts = {}

    # Load each frozen temporal model/origin, capture the exact inference path,
    # and verify replay/scaling before optimization.
    for model_name in models:
        for origin in origins:
            d = root / f"{model_name}_origin{origin}"
            train_df = pd.read_csv(d / "training_panel.csv")
            static_df = pd.read_csv(d / "static_df.csv")
            future_df = pd.read_csv(d / "baseline_future_exog.csv")
            saved_pred = pd.read_csv(d / "evaluation_predictions.csv")

            if int(train_df["ds"].max()) != origin:
                raise RuntimeError(
                    f"{model_name} origin {origin}: training panel ends at "
                    f"{train_df['ds'].max()}"
                )

            nf = NeuralForecast.load(str(d / "neuralforecast_checkpoint"))
            model = nf.models[0]
            model.eval()
            for par in model.parameters():
                par.requires_grad_(False)

            _, captures = core.capture_model_windows(
                nf, model, train_df, static_df, future_df
            )
            uid_list = core.get_uid_list(nf, train_df)
            if len(uid_list) != 224:
                raise RuntimeError(
                    f"{model_name} origin {origin}: expected 224 scaler positions, "
                    f"got {len(uid_list)}"
                )

            case_map = {}
            for uid in selected_run:
                fuid = future_df[
                    future_df["unique_id"].astype(str) == uid
                ].sort_values("ds")
                if len(fuid) != core.H:
                    raise ValueError(
                        f"{model_name} origin {origin} {uid}: "
                        f"expected {core.H} future rows, found {len(fuid)}"
                    )

                z_prev = float(fuid["catch_action"].iloc[0])
                cap = core.locate_captured_window(
                    nf, model, uid, captures, static_df,
                    saved_pred, z_prev, train_df
                )
                uid_pos = uid_list.index(uid)
                cm = core.FrozenCaseModel(
                    nf, model, uid, cap, uid_pos, z_prev
                )

                # Same gradient QA used in development.
                q0 = torch.tensor(
                    core.baseline_q(z_prev),
                    dtype=torch.float64,
                    requires_grad=True,
                    device=cm.device,
                )
                final = cm.forecast_raw(q0.float())[0, -1]
                gg = torch.autograd.grad(
                    final, q0, allow_unused=False
                )[0].detach().cpu().numpy().astype(float)

                qa_rows.append({
                    "model": model_name,
                    "origin": origin,
                    "series_id": uid,
                    "replay_max_abs_prediction_delta":
                        float(cap.replay_max_abs_delta),
                    "catch_scaler_delta":
                        float(cap.catch_scale_delta),
                    "grad_q1": float(gg[0]),
                    "grad_q2": float(gg[1]),
                    "grad_q3": float(gg[2]),
                    "all_three_nonzero_grad":
                        bool(np.all(np.abs(gg) > 1e-10)),
                })
                case_map[uid] = cm

            contexts[(model_name, origin)] = {
                "case_map": case_map,
                "saved_pred": saved_pred,
            }

    qa = pd.DataFrame(qa_rows)
    qa["max_abs_target_gradient"] = (
        qa[["grad_q1", "grad_q2", "grad_q3"]].abs().max(axis=1)
    )
    qa.to_csv(out / "baseline_replay_and_gradient_QA.csv", index=False)

    if (qa["replay_max_abs_prediction_delta"] > core.QA_TOL).any():
        raise RuntimeError("Baseline replay QA failed; see QA CSV.")
    if (qa["catch_scaler_delta"] > core.QA_TOL).any():
        raise RuntimeError("Catch-scaler QA failed; see QA CSV.")

    for model_name, g in qa.groupby("model"):
        if bool((g["max_abs_target_gradient"] <= 1e-10).all()):
            raise RuntimeError(
                f"All {model_name} temporal-evaluation cases have "
                f"zero/near-zero target gradients."
            )

    result_rows = []
    trajectory_rows = []

    case_defs = []
    for model_name in models:
        for origin in origins:
            ctx = contexts[(model_name, origin)]
            saved_pred = ctx["saved_pred"]
            for uid in selected_run:
                sp = saved_pred[
                    saved_pred["unique_id"].astype(str) == uid
                ].sort_values("ds")
                if len(sp) != core.H:
                    raise ValueError(
                        f"{model_name} origin {origin} {uid}: "
                        f"expected {core.H} saved forecast rows, found {len(sp)}"
                    )

                baseline_path = sp["pred_log1p_biomass"].astype(float).to_numpy()
                ybase = float(baseline_path[-1])
                sig = float(sigma[uid])
                cm = ctx["case_map"][uid]

                for kappa in kappas_run:
                    case_defs.append({
                        "model": model_name,
                        "origin": int(origin),
                        "series_id": uid,
                        "kappa": float(kappa),
                        "sigma_train_log": sig,
                        "baseline_final_y": ybase,
                        "target_final_y": ybase + float(kappa) * sig,
                        "z_prev": float(cm.z_prev),
                        "baseline_path": baseline_path,
                        "cm": cm,
                    })

    for idx, case in enumerate(case_defs, start=1):
        cm = case["cm"]
        seed = core.stable_seed(
            "starts",
            case["model"],
            case["origin"],
            case["series_id"],
            case["kappa"],
        )
        starts = core.make_starts(cm.z_prev, n_starts, seed)

        rr = core.run_scipy_solver(
            cm,
            float(case["target_final_y"]),
            starts,
            "SLSQP",
            args.slsqp_maxiter,
        )

        base = {
            k: v for k, v in case.items()
            if k not in {"cm", "baseline_path"}
        }
        result_rows.append(scalarize_result(base, rr))

        # Save full three-step baseline/CF trajectories for later figures.
        q_best = np.asarray(rr["q"], dtype=np.float32)
        with torch.no_grad():
            cf_path = (
                cm.forecast_raw(
                    torch.tensor(q_best, dtype=torch.float32, device=cm.device)
                )[0]
                .detach()
                .cpu()
                .numpy()
                .astype(float)
            )
        z_cf = np.asarray(rr["z"], dtype=float)
        for h in range(core.H):
            trajectory_rows.append({
                "model": case["model"],
                "origin": case["origin"],
                "series_id": case["series_id"],
                "kappa": case["kappa"],
                "horizon": h + 1,
                "year": case["origin"] + h + 1,
                "valid": bool(rr["valid"]),
                "baseline_log1p_biomass":
                    float(case["baseline_path"][h]),
                "cf_log1p_biomass": float(cf_path[h]),
                "target_final_y":
                    float(case["target_final_y"]),
                "baseline_log1p_catch": float(cm.z_prev),
                "cf_log1p_catch": float(z_cf[h]),
                "baseline_catch": float(np.expm1(cm.z_prev)),
                "cf_catch": float(np.expm1(z_cf[h])),
            })

        print(
            f"[{idx}/{len(case_defs)}] {case['model']} "
            f"origin={case['origin']} {case['series_id']} "
            f"k={case['kappa']:.3f} valid={rr['valid']}",
            flush=True,
        )

    results = pd.DataFrame(result_rows)
    results.to_csv(out / "case_counterfactual_results.csv", index=False)
    pd.DataFrame(trajectory_rows).to_csv(
        out / "counterfactual_trajectories.csv", index=False
    )

    # Summaries.
    overall = pd.DataFrame([{"scope": "all", **summarize(results)}])
    overall.to_csv(out / "summary_overall.csv", index=False)

    by_origin = []
    for origin, g in results.groupby("origin"):
        by_origin.append({"origin": int(origin), **summarize(g)})
    pd.DataFrame(by_origin).to_csv(out / "summary_by_origin.csv", index=False)

    by_difficulty = []
    for kappa, g in results.groupby("kappa"):
        by_difficulty.append({"kappa": float(kappa), **summarize(g)})
    pd.DataFrame(by_difficulty).to_csv(
        out / "summary_by_difficulty.csv", index=False
    )

    by_model = []
    for model_name, g in results.groupby("model"):
        by_model.append({"model": model_name, **summarize(g)})
    pd.DataFrame(by_model).to_csv(out / "summary_by_model.csv", index=False)

    by_model_target = []
    for (model_name, kappa), g in results.groupby(["model", "kappa"]):
        by_model_target.append({
            "model": model_name,
            "kappa": float(kappa),
            **summarize(g),
        })
    pd.DataFrame(by_model_target).to_csv(
        out / "summary_by_model_target.csv", index=False
    )

    by_origin_target = []
    for (origin, kappa), g in results.groupby(["origin", "kappa"]):
        by_origin_target.append({
            "origin": int(origin),
            "kappa": float(kappa),
            **summarize(g),
        })
    pd.DataFrame(by_origin_target).to_csv(
        out / "summary_by_origin_target.csv", index=False
    )

    terminal = results[results["origin"].astype(int) == 2021].copy()
    terminal.to_csv(
        out / "terminal_2022_2024_case_results.csv", index=False
    )
    pd.DataFrame([{
        "origin": 2021,
        "window": "2022-2024",
        **summarize(terminal),
    }]).to_csv(
        out / "terminal_2022_2024_summary.csv", index=False
    )

    meta = {
        "experiment": "frozen_SLSQP_temporal_counterfactual_evaluation",
        "neuralforecast": getattr(neuralforecast, "__version__", "unknown"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "models": list(models),
        "origins": list(origins),
        "primary_terminal_origin": 2021,
        "primary_terminal_window": [2022, 2023, 2024],
        "selected_series_count": len(selected_run),
        "cases": int(len(results)),
        "horizon": int(core.H),
        "kappas": list(map(float, kappas_run)),
        "sigma_source": str(sigma_path),
        "sigma_frozen_through_year": 2014,
        "lambda_s": 0.25,
        "catch_delta_bounds": [float(core.DELTA_LOW), float(core.DELTA_HIGH)],
        "solver": "SLSQP",
        "n_starts": int(n_starts),
        "slsqp_maxiter": int(args.slsqp_maxiter),
        "target_tolerance": float(core.TARGET_TOL),
        "qa_tolerance": float(core.QA_TOL),
        "smoke": bool(args.smoke),
        "selection_or_tuning_on_temporal_outcomes": False,
    }
    save_json(meta, out / "experiment_metadata.json")

    print("\nOverall temporal CF summary:")
    print(overall.to_string(index=False))
    print("\nBy origin:")
    print(pd.DataFrame(by_origin).to_string(index=False))
    print("\nBy difficulty:")
    print(pd.DataFrame(by_difficulty).to_string(index=False))
    print("\nPrimary terminal holdout:")
    print(pd.read_csv(out / "terminal_2022_2024_summary.csv").to_string(index=False))
    print(f"\nResults written to: {out}")


if __name__ == "__main__":
    main()