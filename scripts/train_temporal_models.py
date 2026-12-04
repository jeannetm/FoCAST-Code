#!/usr/bin/env python3
"""Train frozen NeuralForecast models for final temporal evaluation.

Temporal evaluation origins:
  2018 -> forecasts 2019-2021
  2019 -> forecasts 2020-2022
  2020 -> forecasts 2021-2023
  2021 -> forecasts 2022-2024  (primary terminal holdout)

IMPORTANT:
- One seed per architecture is frozen from development origins 2014/2015 only.
- No seed/model/hyperparameter selection uses outcomes after 2015.
- The original training/data/exogenous construction is reused exactly by
  importing the shared frozen implementation from focast.training.
- Realized future biomass is used only for post-hoc evaluation after the
  frozen model has been fit and forecast; it never changes model choice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from focast import training as base

FROZEN_SEEDS = {
    "NBEATSx": 2,
    "NHITS": 1,
    "TiDE": 2,
    "GRU": 3,
}

ORIGINS = (2018, 2019, 2020, 2021)
MODELS = ("NBEATSx", "NHITS", "TiDE", "GRU")
MAX_STEPS = 1500


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data",
        default="data/modeling_panel_main_224series_1983_2024.csv",
        help="Frozen 224-series panel.",
    )
    p.add_argument(
        "--out",
        default="outputs/temporal_models",
    )
    p.add_argument(
        "--origins",
        nargs="+",
        type=int,
        default=list(ORIGINS),
    )
    p.add_argument(
        "--accelerator",
        default="auto",
        help="PyTorch Lightning accelerator: auto, cpu, gpu, mps.",
    )
    p.add_argument("--verbose", action="store_true")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate data, origins, seed freeze, and prospective future frames without fitting.",
    )
    args = p.parse_args()

    data_path = Path(args.data).resolve()
    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(data_path)
    from neuralforecast import NeuralForecast
    import neuralforecast
    import torch

    if getattr(neuralforecast, "__version__", "") != "3.3.0":
        raise RuntimeError(
            f"Frozen pipeline requires neuralforecast==3.3.0; "
            f"found {getattr(neuralforecast, '__version__', 'unknown')}"
        )

    origins = tuple(int(x) for x in args.origins)
    bad = sorted(set(origins) - set(ORIGINS))
    if bad:
        raise ValueError(f"Allowed final temporal-evaluation origins are {ORIGINS}; got {bad}")

    df = base.load_panel(data_path)
    static_df, static_cols, static_mapping = base.build_static_frame(df)

    # Structural/data QA.
    if int(df["series_id"].nunique()) != 224:
        raise ValueError(f"Expected 224 series, found {df['series_id'].nunique()}")
    if int(df["Year"].max()) < 2024:
        raise ValueError("Frozen panel must extend through 2024.")

    static_df.to_csv(out_root / "static_df.csv", index=False)
    static_mapping.to_csv(out_root / "static_feature_mapping.csv", index=False)

    # Record prospective construction before any model is trained.
    frame_rows = []
    for origin in origins:
        train_df = base.build_train_frame(df, origin)
        future_df = base.build_future_frame(df, origin)
        actual_df = base.build_actual_frame(df, origin)

        expected_years = [origin + 1, origin + 2, origin + 3]
        got_years = sorted(map(int, future_df["ds"].unique()))
        if got_years != expected_years:
            raise RuntimeError(
                f"Origin {origin}: future years {got_years}, expected {expected_years}"
            )
        if int(train_df["ds"].max()) != origin:
            raise RuntimeError(
                f"Origin {origin}: training data unexpectedly ends at "
                f"{int(train_df['ds'].max())}"
            )

        origin_dir = out_root / f"origin_{origin}"
        origin_dir.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(origin_dir / "training_panel.csv", index=False)
        future_df.to_csv(origin_dir / "baseline_future_exog.csv", index=False)
        actual_df.to_csv(origin_dir / "evaluation_actuals.csv", index=False)

        frame_rows.append({
            "origin": origin,
            "train_last_year": int(train_df["ds"].max()),
            "future_years": ",".join(map(str, got_years)),
            "n_train_rows": int(len(train_df)),
            "n_future_rows": int(len(future_df)),
            "n_actual_rows": int(len(actual_df)),
        })

    pd.DataFrame(frame_rows).to_csv(
        out_root / "temporal_frame_QA.csv", index=False
    )

    metadata = {
        "protocol": "frozen final temporal evaluation",
        "origins": list(origins),
        "origin_to_forecast_window": {
            str(o): [o + 1, o + 2, o + 3] for o in origins
        },
        "primary_terminal_origin": 2021,
        "primary_terminal_window": [2022, 2023, 2024],
        "models": list(MODELS),
        "frozen_seed_by_model": FROZEN_SEEDS,
        "seed_selection_source": "pooled development MAE over origins 2014 and 2015 only",
        "max_steps": MAX_STEPS,
        "internal_val_size": int(base.VAL_SIZE),
        "input_size": int(base.INPUT_SIZE),
        "horizon": int(base.H),
        "catch_baseline": "persistence from last fully observed annual catch (origin-1)",
        "sst_context": "damped Holt fit using annual SST through origin-1",
        "future_outcomes_used_for_selection": False,
        "future_actuals_role": "post-hoc forecast evaluation only",
        "data_file": data_path.name,
        "data_sha256": sha256(data_path),
        "base_training_module": "focast.training",
        "environment": {
            "python": platform.python_version(),
            "neuralforecast": getattr(neuralforecast, "__version__", "unknown"),
            "torch": torch.__version__,
        },
    }
    save_json(metadata, out_root / "global_metadata.json")

    if args.dry_run:
        print("\nFROZEN SEEDS:")
        for m in MODELS:
            print(f"  {m}: {FROZEN_SEEDS[m]}")
        print("\nTemporal frame QA:")
        print(pd.DataFrame(frame_rows).to_string(index=False))
        print(f"\nDry run complete. Outputs written to: {out_root}")
        return

    metrics_rows = []
    serialization_rows = []

    for origin in origins:
        origin_dir = out_root / f"origin_{origin}"
        train_df = pd.read_csv(origin_dir / "training_panel.csv")
        future_df = pd.read_csv(origin_dir / "baseline_future_exog.csv")
        actual_df = pd.read_csv(origin_dir / "evaluation_actuals.csv")

        for model_name in MODELS:
            seed = int(FROZEN_SEEDS[model_name])
            print(
                f"\n=== {model_name} | origin {origin} | FROZEN seed {seed} ===",
                flush=True,
            )

            t0 = time.time()

            model = base.make_model(
                model_name,
                static_cols,
                seed,
                MAX_STEPS,
                args.accelerator,
            )
            nf = NeuralForecast(
                models=[model],
                freq=1,
                local_scaler_type="standard",
            )
            nf.fit(
                df=train_df,
                static_df=static_df,
                val_size=base.VAL_SIZE,
                verbose=args.verbose,
            )

            pred = nf.predict(
                df=train_df,
                static_df=static_df,
                futr_df=future_df,
                verbose=False,
            )
            scored, metrics = base.score_predictions(
                pred, actual_df, model_name
            )

            elapsed = time.time() - t0

            model_dir = out_root / f"{model_name}_origin{origin}"
            if model_dir.exists():
                shutil.rmtree(model_dir)
            model_dir.mkdir(parents=True, exist_ok=True)

            nf.save(
                path=str(model_dir / "neuralforecast_checkpoint"),
                overwrite=True,
                save_dataset=False,
            )
            train_df.to_csv(model_dir / "training_panel.csv", index=False)
            static_df.to_csv(model_dir / "static_df.csv", index=False)
            future_df.to_csv(model_dir / "baseline_future_exog.csv", index=False)
            scored.to_csv(model_dir / "evaluation_predictions.csv", index=False)

            row = {
                "model": model_name,
                "origin": origin,
                "seed": seed,
                **metrics,
                "fit_plus_predict_seconds": float(elapsed),
                "selection_used_this_metric": False,
            }
            metrics_rows.append(row)
            save_json(row, model_dir / "evaluation_metrics.json")

            # Serialization QA: reload checkpoint and reproduce the same forecast.
            nf2 = NeuralForecast.load(
                str(model_dir / "neuralforecast_checkpoint")
            )
            pred2 = nf2.predict(
                df=train_df,
                static_df=static_df,
                futr_df=future_df,
                verbose=False,
            )
            scored2, _ = base.score_predictions(
                pred2, actual_df, model_name
            )
            merged = scored.merge(
                scored2[["unique_id", "ds", "pred_log1p_biomass"]],
                on=["unique_id", "ds"],
                suffixes=("_saved", "_reloaded"),
            )
            reload_delta = float(
                np.max(
                    np.abs(
                        merged["pred_log1p_biomass_saved"]
                        - merged["pred_log1p_biomass_reloaded"]
                    )
                )
            )
            qa = {
                "model": model_name,
                "origin": origin,
                "seed": seed,
                "max_abs_reload_prediction_delta": reload_delta,
            }
            serialization_rows.append(qa)
            save_json(qa, model_dir / "serialization_qa.json")

            print(row, flush=True)

    metrics_df = pd.DataFrame(metrics_rows).sort_values(
        ["origin", "model"]
    ).reset_index(drop=True)
    metrics_df.to_csv(out_root / "forecast_evaluation_metrics.csv", index=False)

    pd.DataFrame(serialization_rows).sort_values(
        ["origin", "model"]
    ).to_csv(out_root / "serialization_QA.csv", index=False)

    # Aggregate forecast evaluation for reporting only; never feeds back into selection.
    summary = (
        metrics_df.groupby("model", as_index=False)
        .agg(
            mean_mae_log=("external_mae_log", "mean"),
            median_mae_log=("external_mae_log", "median"),
            mean_rmse_log=("external_rmse_log", "mean"),
            n_origins=("origin", "nunique"),
        )
        .sort_values("mean_mae_log")
        .reset_index(drop=True)
    )
    summary.to_csv(out_root / "forecast_summary_by_model.csv", index=False)

    # Primary terminal holdout subset.
    terminal = metrics_df[metrics_df["origin"] == 2021].copy()
    terminal.to_csv(out_root / "terminal_2022_2024_forecast_metrics.csv", index=False)

    # Reproducibility manifest.
    manifest = []
    for path in sorted(p for p in out_root.rglob("*") if p.is_file()):
        manifest.append({
            "file": str(path.relative_to(out_root)),
            "sha256": sha256(path),
            "bytes": int(path.stat().st_size),
        })
    pd.DataFrame(manifest).to_csv(out_root / "SHA256SUMS.csv", index=False)

    print("\nForecast evaluation metrics:")
    print(metrics_df.to_string(index=False))
    print("\nSummary by model:")
    print(summary.to_string(index=False))
    print("\nPrimary terminal holdout (origin 2021 -> 2022-2024):")
    print(terminal.to_string(index=False))
    print(f"\nFinished. Frozen temporal-evaluation checkpoints: {out_root}")


if __name__ == "__main__":
    main()