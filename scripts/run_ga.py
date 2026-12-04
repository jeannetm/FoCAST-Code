#!/usr/bin/env python3
"""Matched-budget GA vs frozen SLSQP on final temporal-evaluation cases.

Uses the completed frozen SLSQP temporal run as the primary budget source.
For every case, each of five independent GA runs receives exactly the number
of forward-model evaluations used by SLSQP on that same case.

The frozen GA protocol is implemented in focast.ga.
No GA tuning is performed on temporal-evaluation outcomes.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from focast import core
from focast.ga import run_ga

GA_SEEDS = (1, 2, 3, 4, 5)


def save_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def as_bool(x):
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    return str(x).strip().lower() in {"true", "1", "yes"}


def summarize_ga_seed(g: pd.DataFrame) -> dict:
    valid = g[g["valid"] == True]  # noqa: E712
    joint = g[(g["valid"] == True) & (g["slsqp_valid"] == True)]  # noqa: E712
    return {
        "n_cases": int(len(g)),
        "n_valid": int(g["valid"].sum()),
        "validity_rate": float(g["valid"].mean()),
        "median_J_valid": float(valid["J"].median()) if len(valid) else np.nan,
        "median_rel_J_gap_vs_slsqp_joint_valid":
            float(joint["rel_J_gap_vs_slsqp"].median()) if len(joint) else np.nan,
        "p90_rel_J_gap_vs_slsqp_joint_valid":
            float(joint["rel_J_gap_vs_slsqp"].quantile(0.90)) if len(joint) else np.nan,
        "median_wall_seconds": float(g["wall_seconds"].median()),
        "p90_wall_seconds": float(g["wall_seconds"].quantile(0.90)),
        "median_forward_evals": float(g["n_forward_evals"].median()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoints", default="outputs/temporal_models")
    p.add_argument("--selected-series", default="data/selected_series.csv")
    p.add_argument(
        "--slsqp-results",
        default="outputs/slsqp/case_counterfactual_results.csv",
    )
    p.add_argument("--out", default="outputs/ga")
    p.add_argument("--ga-seeds", nargs="+", type=int, default=list(GA_SEEDS))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    from neuralforecast import NeuralForecast
    import neuralforecast
    import torch

    if getattr(neuralforecast, "__version__", "") != "3.3.0":
        raise RuntimeError(
            f"Frozen pipeline requires neuralforecast==3.3.0; "
            f"found {getattr(neuralforecast, '__version__', 'unknown')}"
        )

    root = Path(args.checkpoints).resolve()
    selected = pd.read_csv(args.selected_series)
    selected_ids = selected["series_id"].astype(str).tolist()
    if len(selected_ids) != 8:
        raise ValueError(f"Expected 8 selected series, found {len(selected_ids)}")

    slsqp = pd.read_csv(args.slsqp_results)
    required = {
        "model", "origin", "series_id", "kappa", "target_final_y",
        "valid", "J", "n_forward_evals"
    }
    missing = required - set(slsqp.columns)
    if missing:
        raise ValueError(f"SLSQP result file missing columns: {sorted(missing)}")
    if not args.smoke and len(slsqp) != 384:
        raise ValueError(f"Expected 384 SLSQP temporal cases, found {len(slsqp)}")

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    run_cases = slsqp.head(2).copy() if args.smoke else slsqp.copy()
    ga_seeds = list(args.ga_seeds[:2]) if args.smoke else list(args.ga_seeds)

    # Build only contexts needed by the run.
    contexts = {}
    qa_rows = []

    pairs = (
        run_cases[["model", "origin"]]
        .drop_duplicates()
        .itertuples(index=False)
    )

    for pair in pairs:
        model_name = str(pair.model)
        origin = int(pair.origin)

        d = root / f"{model_name}_origin{origin}"
        train_df = pd.read_csv(d / "training_panel.csv")
        static_df = pd.read_csv(d / "static_df.csv")
        future_df = pd.read_csv(d / "baseline_future_exog.csv")
        saved_pred = pd.read_csv(d / "evaluation_predictions.csv")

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

        needed_ids = sorted(
            run_cases[
                (run_cases["model"].astype(str) == model_name)
                & (run_cases["origin"].astype(int) == origin)
            ]["series_id"].astype(str).unique()
        )

        case_map = {}
        for uid in needed_ids:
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
            case_map[uid] = cm

            qa_rows.append({
                "model": model_name,
                "origin": origin,
                "series_id": uid,
                "replay_max_abs_prediction_delta": float(cap.replay_max_abs_delta),
                "catch_scaler_delta": float(cap.catch_scale_delta),
            })

        contexts[(model_name, origin)] = case_map

    qa = pd.DataFrame(qa_rows)
    qa.to_csv(out / "baseline_replay_QA.csv", index=False)
    if len(qa):
        if (qa["replay_max_abs_prediction_delta"] > core.QA_TOL).any():
            raise RuntimeError("Baseline replay QA failed.")
        if (qa["catch_scaler_delta"] > core.QA_TOL).any():
            raise RuntimeError("Catch scaler QA failed.")

    rows = []
    total = len(run_cases) * len(ga_seeds)
    done = 0

    for _, r in run_cases.iterrows():
        model_name = str(r["model"])
        origin = int(r["origin"])
        uid = str(r["series_id"])
        kappa = float(r["kappa"])
        target = float(r["target_final_y"])
        budget = int(r["n_forward_evals"])
        slsqp_valid = as_bool(r["valid"])
        slsqp_J = float(r["J"])

        cm = contexts[(model_name, origin)][uid]

        for ga_seed_label in ga_seeds:
            seed = core.stable_seed(
                "GA",
                ga_seed_label,
                model_name,
                origin,
                uid,
                kappa,
            )
            res = run_ga(cm, target, budget, int(seed))

            if int(res["n_forward_evals"]) != budget:
                raise RuntimeError(
                    f"Budget mismatch: requested {budget}, "
                    f"GA used {res['n_forward_evals']}"
                )

            ga_valid = bool(res["valid"])
            rel_gap = (
                (float(res["J"]) - slsqp_J) / max(abs(slsqp_J), 1e-8)
                if ga_valid and slsqp_valid
                else np.nan
            )

            rows.append({
                "model": model_name,
                "origin": origin,
                "series_id": uid,
                "kappa": kappa,
                "target_final_y": target,
                "ga_seed": int(ga_seed_label),
                "ga_internal_seed": int(seed),
                "valid": ga_valid,
                "J": float(res["J"]),
                "lint": float(res["lint"]),
                "lsmooth": float(res["lsmooth"]),
                "final_y": float(res["final_y"]),
                "shortfall": float(res["shortfall"]),
                "q": json.dumps(np.asarray(res["q"]).tolist()),
                "z": json.dumps(np.asarray(res["z"]).tolist()),
                "n_forward_evals": int(res["n_forward_evals"]),
                "wall_seconds": float(res["wall_seconds"]),
                "budget_matched_exactly":
                    int(res["n_forward_evals"]) == budget,
                "slsqp_valid": slsqp_valid,
                "slsqp_J": slsqp_J,
                "slsqp_forward_evals": budget,
                "rel_J_gap_vs_slsqp": rel_gap,
            })

            done += 1
            if args.smoke or done % 25 == 0 or done == total:
                print(
                    f"[{done}/{total}] {model_name} origin={origin} "
                    f"{uid} k={kappa:.3f} seed={ga_seed_label} "
                    f"GA_valid={ga_valid}",
                    flush=True,
                )

    df = pd.DataFrame(rows)
    df.to_csv(out / "ga_case_seed_results.csv", index=False)

    seed_rows = []
    for seed, g in df.groupby("ga_seed"):
        seed_rows.append({"ga_seed": int(seed), **summarize_ga_seed(g)})
    seed_summary = pd.DataFrame(seed_rows).sort_values("ga_seed")
    seed_summary.to_csv(out / "ga_summary_by_seed.csv", index=False)

    case_rows = []
    group_cols = ["model", "origin", "series_id", "kappa"]
    for keys, g in df.groupby(group_cols):
        valid = g[g["valid"] == True]  # noqa: E712
        case_rows.append({
            "model": keys[0],
            "origin": int(keys[1]),
            "series_id": keys[2],
            "kappa": float(keys[3]),
            "n_ga_seeds": int(len(g)),
            "ga_n_valid": int(g["valid"].sum()),
            "ga_valid_rate": float(g["valid"].mean()),
            "ga_median_J_valid":
                float(valid["J"].median()) if len(valid) else np.nan,
            "ga_best_J_valid":
                float(valid["J"].min()) if len(valid) else np.nan,
            "ga_median_rel_J_gap_vs_slsqp":
                float(valid["rel_J_gap_vs_slsqp"].median())
                if len(valid) and bool(g["slsqp_valid"].iloc[0])
                else np.nan,
            "slsqp_valid": bool(g["slsqp_valid"].iloc[0]),
            "slsqp_J": float(g["slsqp_J"].iloc[0]),
            "slsqp_forward_evals": int(g["slsqp_forward_evals"].iloc[0]),
        })
    case_summary = pd.DataFrame(case_rows)
    case_summary.to_csv(out / "ga_vs_slsqp_case_summary.csv", index=False)

    paired_rows = []
    for seed, g in df.groupby("ga_seed"):
        sv = g["slsqp_valid"].astype(bool)
        gv = g["valid"].astype(bool)
        paired_rows.append({
            "ga_seed": int(seed),
            "both_valid": int((sv & gv).sum()),
            "ga_only_valid": int((~sv & gv).sum()),
            "slsqp_only_valid": int((sv & ~gv).sum()),
            "both_invalid": int((~sv & ~gv).sum()),
        })
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(out / "paired_validity_by_seed.csv", index=False)

    def breakdown(group_col, filename):
        out_rows = []
        for key, g in df.groupby(group_col):
            dedup = g.drop_duplicates(
                ["model", "origin", "series_id", "kappa"]
            )
            out_rows.append({
                group_col: key,
                **summarize_ga_seed(g),
                "slsqp_validity_rate": float(dedup["slsqp_valid"].mean()),
            })
        z = pd.DataFrame(out_rows)
        z.to_csv(out / filename, index=False)
        return z

    by_origin = breakdown("origin", "ga_summary_by_origin.csv")
    by_kappa = breakdown("kappa", "ga_summary_by_difficulty.csv")
    by_model = breakdown("model", "ga_summary_by_model.csv")

    terminal = df[df["origin"].astype(int) == 2021]
    terminal_rows = []
    for seed, g in terminal.groupby("ga_seed"):
        terminal_rows.append({
            "ga_seed": int(seed),
            **summarize_ga_seed(g),
        })
    terminal_summary = pd.DataFrame(terminal_rows)
    terminal_summary.to_csv(
        out / "terminal_2022_2024_ga_summary_by_seed.csv",
        index=False,
    )

    slsqp_unique = df.drop_duplicates(
        ["model", "origin", "series_id", "kappa"]
    )
    global_summary = {
        "experiment": "temporal_matched_budget_GA_vs_frozen_SLSQP",
        "cases": int(len(slsqp_unique)),
        "ga_seeds": list(map(int, ga_seeds)),
        "ga_runs": int(len(df)),
        "matched_budget_exact_all":
            bool(df["budget_matched_exactly"].all()),
        "slsqp_validity_rate":
            float(slsqp_unique["slsqp_valid"].mean()),
        "ga_validity_mean_across_seeds":
            float(seed_summary["validity_rate"].mean()),
        "ga_validity_sd_across_seeds":
            float(seed_summary["validity_rate"].std(ddof=1))
            if len(seed_summary) > 1 else 0.0,
        "ga_validity_min_across_seeds":
            float(seed_summary["validity_rate"].min()),
        "ga_validity_max_across_seeds":
            float(seed_summary["validity_rate"].max()),
        "median_of_seedwise_median_J":
            float(seed_summary["median_J_valid"].median()),
        "median_of_seedwise_median_rel_J_gap":
            float(
                seed_summary[
                    "median_rel_J_gap_vs_slsqp_joint_valid"
                ].median()
            ),
        "ga_median_wall_seconds":
            float(df["wall_seconds"].median()),
        "slsqp_median_forward_budget":
            float(slsqp_unique["slsqp_forward_evals"].median()),
        "primary_terminal_origin": 2021,
        "primary_terminal_window": "2022-2024",
    }
    save_json(global_summary, out / "comparison_summary.json")

    meta = {
        "experiment": "temporal_matched_budget_GA_vs_frozen_SLSQP",
        "neuralforecast": getattr(neuralforecast, "__version__", "unknown"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cases": int(len(slsqp_unique)),
        "ga_seeds": list(map(int, ga_seeds)),
        "primary_budget_rule":
            "Each independent GA replicate receives exactly the forward-evaluation "
            "count used by frozen 8-start SLSQP for the same temporal case.",
        "selection_or_tuning_on_temporal_outcomes": False,
        "constraint_handling":
            "Frozen feasibility-first GA protocol from development.",
        "smoke": bool(args.smoke),
    }
    save_json(meta, out / "experiment_metadata.json")

    print("\nGA summary by seed:")
    print(seed_summary.to_string(index=False))
    print("\nPaired validity by seed:")
    print(paired.to_string(index=False))
    print("\nGA summary by origin:")
    print(by_origin.to_string(index=False))
    print("\nPrimary terminal GA summary by seed:")
    print(terminal_summary.to_string(index=False))
    print("\nGlobal comparison:")
    print(json.dumps(global_summary, indent=2))
    print(f"\nResults written to: {out}")


if __name__ == "__main__":
    main()