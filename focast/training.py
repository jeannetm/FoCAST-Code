#!/usr/bin/env python3
"""Forecasting utilities and frozen model-training protocol for the FoCAST study.

Outputs 8 selected checkpoints: 4 models x 2 validation origins.
Model selection is development-only: three random seeds are trained per model/origin
and the seed with lowest prospective 3-step MAE is retained.

Test-period data are never used for model selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import Holt

H = 3
INPUT_SIZE = 12
DEFAULT_ORIGINS = [2014, 2015]
DEFAULT_SEEDS = [1, 2, 3]
DEFAULT_MODELS = ["NBEATSx", "NHITS", "TiDE", "GRU"]
VAL_SIZE = 6
FUTR_COLS = ["catch_action", "sst_context"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sanitize_token(x: str) -> str:
    out = "".join(ch if ch.isalnum() else "_" for ch in str(x))
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def load_panel(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {
        "Latin", "Area", "CatchRegion", "Year", "log1p_biomass_index",
        "log1p_catch_lag1_reported", "catch_tons_reported", "sst_lag1_footprint_c",
        "sst_footprint_c",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required panel columns: {sorted(missing)}")

    df = df.copy()
    df["series_id"] = df["Latin"].astype(str) + "__A" + df["Area"].astype(str)
    df = df.sort_values(["series_id", "Year"]).reset_index(drop=True)

    # Causal imputation for the small number of historical catch gaps.
    # Never use future observations to fill a past value.
    df["log1p_catch_lag1_model"] = (
        df.groupby(["Latin", "CatchRegion"])["log1p_catch_lag1_reported"]
          .ffill()
          .fillna(0.0)
    )
    df["catch_tons_model"] = (
        df.groupby(["Latin", "CatchRegion"])["catch_tons_reported"]
          .ffill()
          .fillna(0.0)
    )

    n_series = df["series_id"].nunique()
    if n_series != 224:
        raise ValueError(f"Expected frozen 224-series panel, found {n_series} series")
    if df["Year"].min() != 1983 or df["Year"].max() != 2024:
        raise ValueError("Expected frozen 1983-2024 panel")
    return df


def build_static_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    """Stable one-hot static species/area features.

    We use numeric one-hot static features rather than relying on categorical-embedding
    internals. This is portable across NeuralForecast 3.x and preserves species/area identity.
    """
    meta = (
        df[["series_id", "Latin", "Area", "CatchRegion"]]
        .drop_duplicates()
        .sort_values("series_id")
        .reset_index(drop=True)
    )
    species = sorted(meta["Latin"].unique().tolist())
    areas = sorted(int(x) for x in meta["Area"].unique())

    species_map = {s: f"sp_{i:02d}_{sanitize_token(s)}" for i, s in enumerate(species)}
    area_map = {a: f"area_{a}" for a in areas}
    static_cols = list(species_map.values()) + list(area_map.values())

    rows = []
    for r in meta.itertuples(index=False):
        rec = {"unique_id": r.series_id}
        rec.update({c: 0.0 for c in static_cols})
        rec[species_map[r.Latin]] = 1.0
        rec[area_map[int(r.Area)]] = 1.0
        rows.append(rec)
    static_df = pd.DataFrame(rows)

    mapping_rows = [
        {"feature": col, "type": "species", "value": species}
        for species, col in species_map.items()
    ] + [
        {"feature": col, "type": "area", "value": str(area)}
        for area, col in area_map.items()
    ]
    return static_df, static_cols, pd.DataFrame(mapping_rows)


def build_train_frame(df: pd.DataFrame, origin: int) -> pd.DataFrame:
    x = df[df["Year"] <= origin].copy()
    out = pd.DataFrame({
        "unique_id": x["series_id"],
        "ds": x["Year"].astype(int),
        "y": x["log1p_biomass_index"].astype(float),
        # Row Year=y uses annual catch/SST from covariate year y-1.
        "catch_action": x["log1p_catch_lag1_model"].astype(float),
        "sst_context": x["sst_lag1_footprint_c"].astype(float),
    })
    if out.isna().any().any():
        raise ValueError(f"NaNs remain in training frame for origin {origin}")
    return out.sort_values(["unique_id", "ds"]).reset_index(drop=True)


def forecast_sst_area(df: pd.DataFrame, area: int, origin: int) -> np.ndarray:
    # At Q1 origin t, last fully observed annual SST is t-1.
    s = (
        df[df["Area"] == area][["Year", "sst_footprint_c"]]
        .drop_duplicates()
        .sort_values("Year")
    )
    hist = s[s["Year"] <= origin - 1]["sst_footprint_c"].to_numpy(float)
    fit = Holt(
        hist,
        damped_trend=True,
        exponential=False,
        initialization_method="estimated",
    ).fit(optimized=True)
    return np.asarray(fit.forecast(H), dtype=float)


def build_future_frame(df: pd.DataFrame, origin: int) -> pd.DataFrame:
    meta = (
        df[["series_id", "Latin", "Area", "CatchRegion"]]
        .drop_duplicates()
        .sort_values("series_id")
    )
    sst_cache = {
        int(area): forecast_sst_area(df, int(area), origin)
        for area in sorted(df["Area"].unique())
    }
    rows = []
    for r in meta.itertuples(index=False):
        row0 = df[(df["series_id"] == r.series_id) & (df["Year"] == origin)]
        if len(row0) != 1:
            raise ValueError(f"Could not locate origin row for {r.series_id}, {origin}")
        # Business-as-usual future catch: persistence from last fully observed catch (t-1).
        base_log_catch = float(row0.iloc[0]["log1p_catch_lag1_model"])
        sst = sst_cache[int(r.Area)]
        for h in range(1, H + 1):
            rows.append({
                "unique_id": r.series_id,
                "ds": origin + h,
                "catch_action": base_log_catch,
                "sst_context": float(sst[h - 1]),
            })
    return pd.DataFrame(rows).sort_values(["unique_id", "ds"]).reset_index(drop=True)


def build_actual_frame(df: pd.DataFrame, origin: int) -> pd.DataFrame:
    x = df[df["Year"].between(origin + 1, origin + H)].copy()
    return pd.DataFrame({
        "unique_id": x["series_id"],
        "ds": x["Year"].astype(int),
        "actual_log1p_biomass": x["log1p_biomass_index"].astype(float),
    }).sort_values(["unique_id", "ds"]).reset_index(drop=True)


def model_kwargs_common(static_cols: list[str], seed: int, max_steps: int, accelerator: str) -> dict:
    return dict(
        h=H,
        input_size=INPUT_SIZE,
        futr_exog_list=FUTR_COLS,
        stat_exog_list=static_cols,
        loss=None,  # inserted after NeuralForecast import
        valid_loss=None,
        max_steps=max_steps,
        learning_rate=1e-3,
        val_check_steps=50,
        early_stop_patience_steps=10,
        batch_size=64,
        valid_batch_size=128,
        windows_batch_size=1024,
        inference_windows_batch_size=-1,
        scaler_type="identity",  # outer NeuralForecast does per-series standard scaling
        random_seed=seed,
        alias=None,
        accelerator=accelerator,
        devices=1,
        enable_checkpointing=False,
        logger=False,
    )


def make_model(name: str, static_cols: list[str], seed: int, max_steps: int, accelerator: str):
    from neuralforecast.models import NBEATSx, NHITS, TiDE, GRU
    from neuralforecast.losses.pytorch import MSE, MAE

    common = model_kwargs_common(static_cols, seed, max_steps, accelerator)
    common["loss"] = MSE()
    common["valid_loss"] = MAE()
    common["alias"] = name

    if name == "NBEATSx":
        return NBEATSx(
            **common,
            stack_types=["identity", "trend", "exogenous"],
            n_blocks=[1, 1, 1],
            mlp_units=[[256, 256], [256, 256], [256, 256]],
            dropout_prob_theta=0.05,
            activation="ReLU",
        )
    if name == "NHITS":
        return NHITS(
            **common,
            n_blocks=[1, 1, 1],
            mlp_units=[[256, 256], [256, 256], [256, 256]],
            n_pool_kernel_size=[2, 2, 1],
            n_freq_downsample=[3, 2, 1],
            pooling_mode="MaxPool1d",
            interpolation_mode="linear",
            dropout_prob_theta=0.05,
        )
    if name == "TiDE":
        return TiDE(
            **common,
            hidden_size=256,
            decoder_output_dim=32,
            temporal_decoder_dim=128,
            dropout=0.10,
            layernorm=False,  # final frozen TiDE configuration used in the paper
            num_decoder_layers=2,
            temporal_width=8,
        )
    if name == "GRU":
        # recurrent=True ensures early future catch actions can propagate to later forecasts.
        return GRU(
            **common,
            inference_input_size=INPUT_SIZE,
            h_train=H,
            encoder_n_layers=2,
            encoder_hidden_size=128,
            encoder_dropout=0.05,
            decoder_hidden_size=128,
            decoder_layers=2,
            recurrent=True,
        )
    raise ValueError(f"Unknown model: {name}")


def identify_forecast_column(pred: pd.DataFrame, expected_alias: str) -> str:
    if expected_alias in pred.columns:
        return expected_alias
    protected = {"unique_id", "ds", "cutoff"}
    candidates = [c for c in pred.columns if c not in protected]
    if len(candidates) != 1:
        raise ValueError(f"Could not uniquely identify forecast column: {candidates}")
    return candidates[0]


def score_predictions(pred: pd.DataFrame, actual: pd.DataFrame, alias: str) -> tuple[pd.DataFrame, dict]:
    col = identify_forecast_column(pred, alias)
    z = pred[["unique_id", "ds", col]].rename(columns={col: "pred_log1p_biomass"})
    z = z.merge(actual, on=["unique_id", "ds"], how="left", validate="one_to_one")
    if z["actual_log1p_biomass"].isna().any():
        raise ValueError("Missing validation actuals after prediction merge")
    err = z["pred_log1p_biomass"] - z["actual_log1p_biomass"]
    z["abs_error"] = err.abs()
    z["sq_error"] = err.pow(2)
    z["horizon"] = z["ds"] - z.groupby("unique_id")["ds"].transform("min") + 1
    metrics = {
        "external_mae_log": float(z["abs_error"].mean()),
        "external_rmse_log": float(np.sqrt(z["sq_error"].mean())),
        "n_predictions": int(len(z)),
    }
    return z, metrics


def save_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def environment_info() -> dict:
    import neuralforecast
    import torch
    import statsmodels
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "neuralforecast": getattr(neuralforecast, "__version__", "unknown"),
        "torch": torch.__version__,
        "statsmodels": statsmodels.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


def dry_run(data_path: Path, out_root: Path):
    df = load_panel(data_path)
    static_df, static_cols, mapping = build_static_frame(df)
    info = {
        "data_sha256": sha256(data_path),
        "rows": int(len(df)),
        "series": int(df["series_id"].nunique()),
        "species": int(df["Latin"].nunique()),
        "areas": int(df["Area"].nunique()),
        "years": [int(df["Year"].min()), int(df["Year"].max())],
        "static_features": len(static_cols),
    }
    for origin in DEFAULT_ORIGINS:
        tr = build_train_frame(df, origin)
        fu = build_future_frame(df, origin)
        ac = build_actual_frame(df, origin)
        info[f"origin_{origin}"] = {
            "train_rows": int(len(tr)),
            "future_rows": int(len(fu)),
            "actual_rows": int(len(ac)),
            "train_last_year": int(tr["ds"].max()),
            "future_years": sorted(map(int, fu["ds"].unique())),
        }
    out_root.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(out_root / "static_feature_mapping.csv", index=False)
    save_json(info, out_root / "dry_run_summary.json")
    print(json.dumps(info, indent=2))


def train(args):
    from neuralforecast import NeuralForecast

    data_path = Path(args.data).resolve()
    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    df = load_panel(data_path)
    static_df, static_cols, static_mapping = build_static_frame(df)
    static_mapping.to_csv(out_root / "static_feature_mapping.csv", index=False)

    env = environment_info()
    if env["neuralforecast"] != "3.3.0":
        print(
            f"WARNING: package was prepared for neuralforecast 3.3.0; running {env['neuralforecast']}.",
            file=sys.stderr,
        )

    global_meta = {
        "protocol": "official NeuralForecast final forecaster freeze",
        "horizon": H,
        "input_size": INPUT_SIZE,
        "origins": args.origins,
        "seeds": args.seeds,
        "models": args.models,
        "internal_val_size": VAL_SIZE,
        "target": "log1p_biomass_index",
        "future_exogenous": FUTR_COLS,
        "catch_baseline": "persistence from last fully observed annual catch (origin-1)",
        "sst_context": "damped Holt fit using annual SST through origin-1",
        "temporal_scaling": "NeuralForecast local_scaler_type='standard' (per-series, fit on origin-specific train panel)",
        "static_encoding": "one-hot species + one-hot DATRAS area",
        "catch_gap_imputation": "causal forward-fill within species x catch-region; remaining missing -> 0",
        "data_file": data_path.name,
        "data_sha256": sha256(data_path),
        "environment": env,
    }
    save_json(global_meta, out_root / "global_metadata.json")
    static_df.to_csv(out_root / "static_df.csv", index=False)

    all_seed_metrics = []
    selected_rows = []

    for origin in args.origins:
        train_df = build_train_frame(df, origin)
        future_df = build_future_frame(df, origin)
        actual_df = build_actual_frame(df, origin)
        origin_dir = out_root / f"origin_{origin}"
        origin_dir.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(origin_dir / "training_panel.csv", index=False)
        future_df.to_csv(origin_dir / "baseline_future_exog.csv", index=False)
        actual_df.to_csv(origin_dir / "validation_actuals.csv", index=False)

        for model_name in args.models:
            print(f"\n=== {model_name} | origin {origin} ===", flush=True)
            best_metric = float("inf")
            best_seed = None
            best_predictions = None
            best_reload_delta = None
            model_dir = out_root / f"{model_name}_origin{origin}"
            audit_dir = out_root / "seed_audit"
            audit_dir.mkdir(parents=True, exist_ok=True)

            seed_rows = []
            for seed in args.seeds:
                t0 = time.time()
                model = make_model(model_name, static_cols, seed, args.max_steps, args.accelerator)
                nf = NeuralForecast(
                    models=[model],
                    freq=1,
                    local_scaler_type="standard",
                )
                nf.fit(
                    df=train_df,
                    static_df=static_df,
                    val_size=VAL_SIZE,
                    verbose=args.verbose,
                )
                pred = nf.predict(
                    df=train_df,
                    static_df=static_df,
                    futr_df=future_df,
                    verbose=False,
                )
                scored, metrics = score_predictions(pred, actual_df, model_name)
                elapsed = time.time() - t0
                row = {
                    "model": model_name,
                    "origin": origin,
                    "seed": seed,
                    **metrics,
                    "seconds": elapsed,
                }
                seed_rows.append(row)
                all_seed_metrics.append(row)
                scored.to_csv(
                    audit_dir / f"{model_name}_origin{origin}_seed{seed}_predictions.csv",
                    index=False,
                )
                print(row, flush=True)

                if metrics["external_mae_log"] < best_metric:
                    best_metric = metrics["external_mae_log"]
                    best_seed = seed
                    best_predictions = scored.copy()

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
                    scored.to_csv(model_dir / "validation_predictions.csv", index=False)
                    save_json(row, model_dir / "selected_metrics.json")

                    # Serialization QA: reload selected checkpoint and reproduce predictions.
                    nf2 = NeuralForecast.load(str(model_dir / "neuralforecast_checkpoint"))
                    pred2 = nf2.predict(
                        df=train_df,
                        static_df=static_df,
                        futr_df=future_df,
                        verbose=False,
                    )
                    scored2, _ = score_predictions(pred2, actual_df, model_name)
                    merged = best_predictions.merge(
                        scored2[["unique_id", "ds", "pred_log1p_biomass"]],
                        on=["unique_id", "ds"],
                        suffixes=("_saved", "_reloaded"),
                    )
                    best_reload_delta = float(
                        np.max(np.abs(
                            merged["pred_log1p_biomass_saved"] -
                            merged["pred_log1p_biomass_reloaded"]
                        ))
                    )
                    save_json(
                        {
                            "model": model_name,
                            "origin": origin,
                            "seed": seed,
                            "max_abs_reload_prediction_delta": best_reload_delta,
                        },
                        model_dir / "serialization_qa.json",
                    )

            pd.DataFrame(seed_rows).to_csv(model_dir / "seed_selection.csv", index=False)
            selected = min(seed_rows, key=lambda r: r["external_mae_log"])
            selected["max_abs_reload_prediction_delta"] = best_reload_delta
            selected_rows.append(selected)
            print(f"SELECTED: {selected}", flush=True)

    pd.DataFrame(all_seed_metrics).to_csv(out_root / "all_seed_metrics.csv", index=False)
    pd.DataFrame(selected_rows).to_csv(out_root / "selected_checkpoint_summary.csv", index=False)

    # Reproducibility manifest.
    manifest_rows = []
    for path in sorted(p for p in out_root.rglob("*") if p.is_file()):
        manifest_rows.append({
            "file": str(path.relative_to(out_root)),
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
        })
    pd.DataFrame(manifest_rows).to_csv(out_root / "SHA256SUMS.csv", index=False)
    print(f"\nFinished. Frozen outputs: {out_root}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data",
        default="data/modeling_panel_main_224series_1983_2024.csv",
        help="Frozen 224-series modeling panel CSV.",
    )
    p.add_argument("--out", default="outputs/development_models")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=DEFAULT_MODELS)
    p.add_argument("--origins", nargs="+", type=int, default=DEFAULT_ORIGINS)
    p.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    p.add_argument("--max-steps", type=int, default=1500)
    p.add_argument(
        "--accelerator",
        default="auto",
        help="PyTorch Lightning accelerator, e.g. auto, cpu, gpu, mps.",
    )
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    data_path = Path(args.data).resolve()
    out_root = Path(args.out).resolve()
    if args.dry_run:
        dry_run(data_path, out_root)
        return
    train(args)


if __name__ == "__main__":
    main()