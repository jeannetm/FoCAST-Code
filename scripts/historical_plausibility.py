#!/usr/bin/env python3
"""Historical plausibility analysis for final temporal counterfactual recourse.

Primary question
----------------
Are the year-to-year catch changes implied by a valid counterfactual similar
to changes historically observed for the same species?

Frozen design
-------------
- Historical reference period: 1983-2014 only.
- Historical action variable: log1p_catch_lag1_reported, matching the model's
  actionable catch covariate.
- Historical changes are computed *within Latin species x CatchRegion* and
  only for consecutive calendar years with both catch values observed.
- Those within-region changes are pooled at the species level to construct
  the primary empirical species-specific distribution.
- Plausibility is an outcome metric only; it is NOT added to the CF objective.
- Primary interval: central 95% empirical interval (2.5th-97.5th percentile).
- Sensitivity: central 90% empirical interval (5th-95th percentile).
- Strong support check: within historical observed min/max.

The script evaluates:
1) frozen SLSQP temporal counterfactuals;
2) frozen GA temporal runs, using the same historical reference distributions.

Only valid counterfactuals are used in the primary plausibility summaries,
but step/case files retain invalid rows for auditability.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_END = 2014
EXPECTED_H = 3


def save_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def empirical_midrank(x: float, values: np.ndarray) -> float:
    """Empirical CDF midrank in [0,1]."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0:
        return np.nan
    less = np.sum(values < x)
    equal = np.sum(values == x)
    return float((less + 0.5 * equal) / n)


def distribution_stats(values: np.ndarray) -> dict:
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return {
            "n_hist_changes": 0,
            "hist_min": np.nan,
            "q025": np.nan,
            "q05": np.nan,
            "q25": np.nan,
            "median": np.nan,
            "q75": np.nan,
            "q95": np.nan,
            "q975": np.nan,
            "hist_max": np.nan,
            "hist_mean": np.nan,
            "hist_sd": np.nan,
        }
    return {
        "n_hist_changes": int(len(v)),
        "hist_min": float(np.min(v)),
        "q025": float(np.quantile(v, 0.025)),
        "q05": float(np.quantile(v, 0.05)),
        "q25": float(np.quantile(v, 0.25)),
        "median": float(np.median(v)),
        "q75": float(np.quantile(v, 0.75)),
        "q95": float(np.quantile(v, 0.95)),
        "q975": float(np.quantile(v, 0.975)),
        "hist_max": float(np.max(v)),
        "hist_mean": float(np.mean(v)),
        "hist_sd": float(np.std(v, ddof=1)) if len(v) > 1 else np.nan,
    }


def build_historical_distributions(panel: pd.DataFrame):
    x = panel[panel["Year"].astype(int) <= TRAIN_END].copy()

    required = {
        "Latin", "CatchRegion", "Year", "log1p_catch_lag1_reported"
    }
    missing = required - set(x.columns)
    if missing:
        raise ValueError(f"Panel missing required columns: {sorted(missing)}")

    # The same commercial-catch series may be copied to several DATRAS areas.
    # Collapse to one row per species x catch-region x year before differencing.
    h = (
        x[["Latin", "CatchRegion", "Year", "log1p_catch_lag1_reported"]]
        .drop_duplicates()
        .sort_values(["Latin", "CatchRegion", "Year"])
        .reset_index(drop=True)
    )

    change_rows = []
    for (latin, region), g in h.groupby(["Latin", "CatchRegion"], sort=True):
        g = g.sort_values("Year")
        years = g["Year"].to_numpy(int)
        z = g["log1p_catch_lag1_reported"].to_numpy(float)

        for i in range(1, len(g)):
            # Require truly consecutive years and both reported values.
            if years[i] - years[i - 1] != 1:
                continue
            if not (np.isfinite(z[i - 1]) and np.isfinite(z[i])):
                continue
            change_rows.append({
                "Latin": str(latin),
                "CatchRegion": str(region),
                "year_from": int(years[i - 1]),
                "year_to": int(years[i]),
                "delta_log_catch": float(z[i] - z[i - 1]),
            })

    changes = pd.DataFrame(change_rows)
    if changes.empty:
        raise RuntimeError("No historical catch changes could be constructed.")

    species_stats = []
    species_values = {}
    for latin, g in changes.groupby("Latin", sort=True):
        vals = g["delta_log_catch"].to_numpy(float)
        species_values[str(latin)] = vals
        species_stats.append({
            "Latin": str(latin),
            "n_catch_regions": int(g["CatchRegion"].nunique()),
            **distribution_stats(vals),
        })

    # Secondary audit distribution by species x catch region.
    regional_stats = []
    for (latin, region), g in changes.groupby(["Latin", "CatchRegion"], sort=True):
        regional_stats.append({
            "Latin": str(latin),
            "CatchRegion": str(region),
            **distribution_stats(g["delta_log_catch"].to_numpy(float)),
        })

    return (
        changes,
        pd.DataFrame(species_stats),
        pd.DataFrame(regional_stats),
        species_values,
    )


def series_mapping(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.copy()
    p["series_id"] = (
        p["Latin"].astype(str) + "__A" + p["Area"].astype(str)
    )
    cols = ["series_id", "Latin", "Area", "CatchRegion"]
    m = p[cols].drop_duplicates()
    if m["series_id"].duplicated().any():
        bad = m[m["series_id"].duplicated(keep=False)].sort_values("series_id")
        raise ValueError(
            "Series-to-species/catch-region mapping is not unique:\n"
            + bad.to_string(index=False)
        )
    return m


def evaluate_step(
    method: str,
    model: str,
    origin: int,
    series_id: str,
    kappa: float,
    valid: bool,
    step: int,
    delta: float,
    latin: str,
    catch_region: str,
    hist_values: np.ndarray,
    stats: dict,
    ga_seed=None,
):
    p = empirical_midrank(delta, hist_values)
    two_sided_tail = (
        float(2.0 * min(p, 1.0 - p)) if np.isfinite(p) else np.nan
    )

    within95 = bool(stats["q025"] <= delta <= stats["q975"])
    within90 = bool(stats["q05"] <= delta <= stats["q95"])
    within_range = bool(stats["hist_min"] <= delta <= stats["hist_max"])

    exceed95 = float(
        max(stats["q025"] - delta, 0.0, delta - stats["q975"])
    )
    exceed90 = float(
        max(stats["q05"] - delta, 0.0, delta - stats["q95"])
    )
    exceed_range = float(
        max(stats["hist_min"] - delta, 0.0, delta - stats["hist_max"])
    )

    return {
        "method": method,
        "model": model,
        "origin": int(origin),
        "series_id": series_id,
        "Latin": latin,
        "CatchRegion": catch_region,
        "kappa": float(kappa),
        "ga_seed": ga_seed,
        "valid": bool(valid),
        "step": int(step),
        "delta_log_catch": float(delta),
        "n_hist_changes_species": int(stats["n_hist_changes"]),
        "hist_q025": float(stats["q025"]),
        "hist_q05": float(stats["q05"]),
        "hist_q95": float(stats["q95"]),
        "hist_q975": float(stats["q975"]),
        "hist_min": float(stats["hist_min"]),
        "hist_max": float(stats["hist_max"]),
        "empirical_midrank": p,
        "empirical_two_sided_tail": two_sided_tail,
        "within_species_95": within95,
        "within_species_90": within90,
        "within_species_observed_range": within_range,
        "exceedance_beyond_95_log": exceed95,
        "exceedance_beyond_90_log": exceed90,
        "exceedance_beyond_observed_range_log": exceed_range,
    }


def aggregate_case_metrics(step_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["method", "model", "origin", "series_id", "Latin",
            "CatchRegion", "kappa", "ga_seed", "valid"]

    for key, g in step_df.groupby(keys, dropna=False, sort=False):
        g = g.sort_values("step")
        if len(g) != EXPECTED_H:
            raise ValueError(
                f"Expected {EXPECTED_H} steps for case {key}; found {len(g)}"
            )
        rows.append({
            "method": key[0],
            "model": key[1],
            "origin": int(key[2]),
            "series_id": key[3],
            "Latin": key[4],
            "CatchRegion": key[5],
            "kappa": float(key[6]),
            "ga_seed": key[7],
            "valid": bool(key[8]),
            "n_steps": int(len(g)),
            "fraction_steps_within_95":
                float(g["within_species_95"].mean()),
            "all_steps_within_95":
                bool(g["within_species_95"].all()),
            "fraction_steps_within_90":
                float(g["within_species_90"].mean()),
            "all_steps_within_90":
                bool(g["within_species_90"].all()),
            "fraction_steps_within_observed_range":
                float(g["within_species_observed_range"].mean()),
            "all_steps_within_observed_range":
                bool(g["within_species_observed_range"].all()),
            "max_exceedance_beyond_95_log":
                float(g["exceedance_beyond_95_log"].max()),
            "max_exceedance_beyond_90_log":
                float(g["exceedance_beyond_90_log"].max()),
            "max_exceedance_beyond_observed_range_log":
                float(g["exceedance_beyond_observed_range_log"].max()),
            "min_empirical_two_sided_tail":
                float(g["empirical_two_sided_tail"].min()),
            "max_abs_delta_log_catch":
                float(g["delta_log_catch"].abs().max()),
        })
    return pd.DataFrame(rows)


def summarize_valid_cases(g: pd.DataFrame) -> dict:
    v = g[g["valid"] == True].copy()  # noqa: E712
    if len(v) == 0:
        return {
            "n_valid_cases": 0,
            "all_steps_within_95_rate": np.nan,
            "mean_fraction_steps_within_95": np.nan,
            "all_steps_within_90_rate": np.nan,
            "mean_fraction_steps_within_90": np.nan,
            "all_steps_within_observed_range_rate": np.nan,
            "median_max_exceedance_95_log": np.nan,
            "p90_max_exceedance_95_log": np.nan,
            "median_min_empirical_two_sided_tail": np.nan,
        }
    return {
        "n_valid_cases": int(len(v)),
        "all_steps_within_95_rate":
            float(v["all_steps_within_95"].mean()),
        "mean_fraction_steps_within_95":
            float(v["fraction_steps_within_95"].mean()),
        "all_steps_within_90_rate":
            float(v["all_steps_within_90"].mean()),
        "mean_fraction_steps_within_90":
            float(v["fraction_steps_within_90"].mean()),
        "all_steps_within_observed_range_rate":
            float(v["all_steps_within_observed_range"].mean()),
        "median_max_exceedance_95_log":
            float(v["max_exceedance_beyond_95_log"].median()),
        "p90_max_exceedance_95_log":
            float(v["max_exceedance_beyond_95_log"].quantile(0.90)),
        "median_min_empirical_two_sided_tail":
            float(v["min_empirical_two_sided_tail"].median()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--panel",
        default="data/modeling_panel_main_224series_1983_2024.csv",
    )
    p.add_argument(
        "--slsqp-trajectories",
        default="outputs/slsqp/counterfactual_trajectories.csv",
    )
    p.add_argument(
        "--slsqp-results",
        default="outputs/slsqp/case_counterfactual_results.csv",
    )
    p.add_argument(
        "--ga-results",
        default="outputs/ga/ga_case_seed_results.csv",
    )
    p.add_argument("--out", default="outputs/plausibility")
    args = p.parse_args()

    panel = pd.read_csv(args.panel)
    mapping = series_mapping(panel)
    map_dict = mapping.set_index("series_id").to_dict(orient="index")

    changes, species_stats, regional_stats, species_values = (
        build_historical_distributions(panel)
    )

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    changes.to_csv(out / "historical_species_region_changes.csv", index=False)
    species_stats.to_csv(
        out / "historical_species_change_distributions.csv", index=False
    )
    regional_stats.to_csv(
        out / "historical_species_region_distribution_audit.csv", index=False
    )

    stats_dict = species_stats.set_index("Latin").to_dict(orient="index")

    # ---------- SLSQP ----------
    traj = pd.read_csv(args.slsqp_trajectories)
    required_traj = {
        "model", "origin", "series_id", "kappa", "horizon", "valid",
        "baseline_log1p_catch", "cf_log1p_catch"
    }
    missing = required_traj - set(traj.columns)
    if missing:
        raise ValueError(
            f"SLSQP trajectory file missing columns: {sorted(missing)}"
        )

    slsqp_step_rows = []
    slsqp_keys = ["model", "origin", "series_id", "kappa"]
    for key, g in traj.groupby(slsqp_keys, sort=False):
        g = g.sort_values("horizon")
        if len(g) != EXPECTED_H:
            raise ValueError(f"SLSQP case {key} has {len(g)} rows")

        model, origin, uid, kappa = key
        meta = map_dict[str(uid)]
        latin = str(meta["Latin"])
        region = str(meta["CatchRegion"])
        vals = species_values[latin]
        stats = stats_dict[latin]

        z_prev = float(g["baseline_log1p_catch"].iloc[0])
        z = g["cf_log1p_catch"].to_numpy(float)
        deltas = np.array(
            [z[0] - z_prev, z[1] - z[0], z[2] - z[1]],
            dtype=float,
        )
        valid = bool(g["valid"].iloc[0])

        for j, d in enumerate(deltas, start=1):
            slsqp_step_rows.append(
                evaluate_step(
                    "SLSQP", str(model), int(origin), str(uid), float(kappa),
                    valid, j, float(d), latin, region, vals, stats, ga_seed=np.nan
                )
            )

    slsqp_steps = pd.DataFrame(slsqp_step_rows)
    slsqp_steps.to_csv(out / "slsqp_plausibility_steps.csv", index=False)
    slsqp_cases = aggregate_case_metrics(slsqp_steps)
    slsqp_cases.to_csv(out / "slsqp_plausibility_cases.csv", index=False)

    # ---------- GA ----------
    ga = pd.read_csv(args.ga_results)
    slsqp_results = pd.read_csv(args.slsqp_results)

    zprev_lookup = (
        slsqp_results[
            ["model", "origin", "series_id", "kappa", "z_prev"]
        ]
        .drop_duplicates()
        .set_index(["model", "origin", "series_id", "kappa"])["z_prev"]
        .to_dict()
    )

    required_ga = {
        "model", "origin", "series_id", "kappa", "ga_seed",
        "valid", "z"
    }
    missing = required_ga - set(ga.columns)
    if missing:
        raise ValueError(f"GA result file missing columns: {sorted(missing)}")

    ga_step_rows = []
    for r in ga.itertuples(index=False):
        uid = str(r.series_id)
        meta = map_dict[uid]
        latin = str(meta["Latin"])
        region = str(meta["CatchRegion"])
        vals = species_values[latin]
        stats = stats_dict[latin]

        lookup_key = (
            str(r.model), int(r.origin), uid, float(r.kappa)
        )
        if lookup_key not in zprev_lookup:
            # Float-safe fallback.
            candidates = slsqp_results[
                (slsqp_results["model"].astype(str) == str(r.model))
                & (slsqp_results["origin"].astype(int) == int(r.origin))
                & (slsqp_results["series_id"].astype(str) == uid)
                & (np.isclose(
                    slsqp_results["kappa"].astype(float),
                    float(r.kappa)
                ))
            ]
            if len(candidates) != 1:
                raise KeyError(f"Could not resolve z_prev for {lookup_key}")
            z_prev = float(candidates["z_prev"].iloc[0])
        else:
            z_prev = float(zprev_lookup[lookup_key])

        z = np.asarray(json.loads(r.z), dtype=float)
        if len(z) != EXPECTED_H:
            raise ValueError(f"GA case {lookup_key} has z length {len(z)}")
        deltas = np.array(
            [z[0] - z_prev, z[1] - z[0], z[2] - z[1]],
            dtype=float,
        )

        for j, d in enumerate(deltas, start=1):
            ga_step_rows.append(
                evaluate_step(
                    "GA", str(r.model), int(r.origin), uid, float(r.kappa),
                    bool(r.valid), j, float(d), latin, region, vals, stats,
                    ga_seed=int(r.ga_seed),
                )
            )

    ga_steps = pd.DataFrame(ga_step_rows)
    ga_steps.to_csv(out / "ga_plausibility_steps.csv", index=False)
    ga_cases = aggregate_case_metrics(ga_steps)
    ga_cases.to_csv(out / "ga_plausibility_cases.csv", index=False)

    # ---------- Summaries ----------
    overall_rows = [
        {"method": "SLSQP", **summarize_valid_cases(slsqp_cases)}
    ]
    for seed, g in ga_cases.groupby("ga_seed"):
        overall_rows.append({
            "method": f"GA_seed_{int(seed)}",
            **summarize_valid_cases(g),
        })
    overall = pd.DataFrame(overall_rows)
    overall.to_csv(out / "plausibility_summary_overall.csv", index=False)

    # SLSQP breakdowns are primary because there is one frozen solution per case.
    def slsqp_breakdown(col: str, filename: str):
        rows = []
        for key, g in slsqp_cases.groupby(col):
            rows.append({col: key, **summarize_valid_cases(g)})
        z = pd.DataFrame(rows)
        z.to_csv(out / filename, index=False)
        return z

    by_origin = slsqp_breakdown("origin", "slsqp_plausibility_by_origin.csv")
    by_model = slsqp_breakdown("model", "slsqp_plausibility_by_model.csv")
    by_kappa = slsqp_breakdown("kappa", "slsqp_plausibility_by_difficulty.csv")
    by_species = slsqp_breakdown("Latin", "slsqp_plausibility_by_species.csv")

    terminal = slsqp_cases[
        slsqp_cases["origin"].astype(int) == 2021
    ].copy()
    terminal_summary = pd.DataFrame([{
        "origin": 2021,
        "window": "2022-2024",
        **summarize_valid_cases(terminal),
    }])
    terminal_summary.to_csv(
        out / "terminal_2022_2024_plausibility_summary.csv", index=False
    )

    # GA pooled only for diagnostics; seed-specific overall is the primary GA view.
    ga_by_seed_origin = []
    for (seed, origin), g in ga_cases.groupby(["ga_seed", "origin"]):
        ga_by_seed_origin.append({
            "ga_seed": int(seed),
            "origin": int(origin),
            **summarize_valid_cases(g),
        })
    pd.DataFrame(ga_by_seed_origin).to_csv(
        out / "ga_plausibility_by_seed_origin.csv", index=False
    )

    metadata = {
        "analysis": "historical plausibility of counterfactual catch changes",
        "historical_period": [1983, 2014],
        "historical_variable": "log1p_catch_lag1_reported",
        "historical_change_construction":
            "Consecutive-year differences computed within Latin x CatchRegion; "
            "changes pooled by Latin species for the primary reference distribution.",
        "primary_plausibility":
            "All three CF annual log-catch changes within species-specific empirical "
            "2.5th-97.5th percentile interval.",
        "sensitivity":
            "Species-specific 5th-95th percentile interval.",
        "strict_support_check":
            "All three CF annual changes within the species-specific historically "
            "observed min/max.",
        "plausibility_in_objective": False,
        "invalid_cases_in_primary_summaries": False,
        "slsqp_cases": int(len(slsqp_cases)),
        "ga_runs": int(len(ga_cases)),
    }
    save_json(metadata, out / "plausibility_metadata.json")

    print("\nHistorical species distributions:")
    print(
        species_stats[
            ["Latin", "n_catch_regions", "n_hist_changes",
             "q025", "q05", "median", "q95", "q975"]
        ].to_string(index=False)
    )

    print("\nOverall plausibility:")
    print(overall.to_string(index=False))

    print("\nSLSQP plausibility by difficulty:")
    print(by_kappa.to_string(index=False))

    print("\nSLSQP plausibility by origin:")
    print(by_origin.to_string(index=False))

    print("\nPrimary terminal holdout plausibility:")
    print(terminal_summary.to_string(index=False))

    print(f"\nResults written to: {out}")


if __name__ == "__main__":
    main()