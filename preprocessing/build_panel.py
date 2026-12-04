from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ensure_parent


AREA_TO_REGION = {1: "a", 2: "b", 3: "a", 4: "b", 5: "c", 6: "c", 7: "b"}


def screen_series(panel: pd.DataFrame, *, screen_start: int = 1983, screen_end: int = 2018) -> pd.DataFrame:
    dev = panel[panel["Year"].between(screen_start, screen_end)].copy()
    expected_years = screen_end - screen_start + 1
    rows: list[dict[str, object]] = []
    for (latin, area), g in dev.groupby(["Latin", "Area"], sort=False):
        n = len(g)
        catch_available = int(g["catch_tons_reported"].notna().sum())
        sst_complete = bool(g["sst_footprint_c"].notna().all() and n == expected_years)
        positive_biomass = int(g["biomass_index_kgph"].fillna(0).gt(0).sum())
        positive_catch = int(g["catch_tons_reported"].fillna(0).gt(0).sum())
        catch_coverage = catch_available / expected_years
        keep = bool(
            n == expected_years
            and catch_coverage >= 0.90
            and sst_complete
            and positive_biomass >= 5
            and positive_catch >= 5
        )
        rows.append({
            "Latin": latin,
            "Area": int(area),
            "screen_years": n,
            "catch_available_years": catch_available,
            "catch_coverage": catch_coverage,
            "positive_biomass_years": positive_biomass,
            "positive_catch_years": positive_catch,
            "complete_sst": sst_complete,
            "retained": keep,
        })
    return pd.DataFrame(rows).sort_values(["Latin", "Area"]).reset_index(drop=True)


def build_panel(
    biomass_path: str | Path,
    catch_path: str | Path,
    sst_path: str | Path,
    *,
    start_year: int = 1983,
    end_year: int = 2024,
    screen_start: int = 1983,
    screen_end: int = 2018,
    expect_series: int | None = 224,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    biomass = pd.read_csv(biomass_path)
    catch = pd.read_csv(catch_path)
    sst = pd.read_csv(sst_path)

    base = biomass[biomass["Year"].between(start_year, end_year)].copy()
    base["Area"] = pd.to_numeric(base["Area"], errors="raise").astype(int)
    base["Year"] = pd.to_numeric(base["Year"], errors="raise").astype(int)
    base["CatchRegion"] = base["Area"].map(AREA_TO_REGION)

    current_catch_cols = [
        "Latin", "CatchRegion", "Year", "catch_tons_reported", "catch_tons_strict", "catch_source",
        "catch_confidential_flag", "catch_historical_partial_flag",
    ]
    base = base.merge(catch[current_catch_cols], on=["Latin", "CatchRegion", "Year"], how="left", validate="many_to_one")
    base = base.merge(sst[["Area", "Year", "sst_footprint_c"]], on=["Area", "Year"], how="left", validate="many_to_one")

    lag_catch = catch[current_catch_cols].copy()
    lag_catch["Year"] = lag_catch["Year"] + 1
    lag_catch = lag_catch.rename(columns={
        "catch_tons_reported": "catch_lag1_tons_reported",
        "catch_tons_strict": "catch_lag1_tons_strict",
        "catch_source": "catch_lag1_source",
        "catch_confidential_flag": "catch_lag1_confidential_flag",
        "catch_historical_partial_flag": "catch_lag1_historical_partial_flag",
    })
    base = base.merge(lag_catch, on=["Latin", "CatchRegion", "Year"], how="left", validate="many_to_one")

    lag_sst = sst[["Area", "Year", "sst_footprint_c"]].copy()
    lag_sst["Year"] = lag_sst["Year"] + 1
    lag_sst = lag_sst.rename(columns={"sst_footprint_c": "sst_lag1_footprint_c"})
    base = base.merge(lag_sst, on=["Area", "Year"], how="left", validate="many_to_one")

    base["target_year"] = base["Year"]
    base["covariate_year"] = base["Year"] - 1
    base["log1p_catch_lag1_reported"] = np.log1p(base["catch_lag1_tons_reported"])

    screen = screen_series(base, screen_start=screen_start, screen_end=screen_end)
    retained = screen.loc[screen["retained"], ["Latin", "Area"]]
    if expect_series is not None and len(retained) != expect_series:
        raise ValueError(
            f"Panel screen retained {len(retained)} series, expected {expect_series}. "
            "Check raw-source snapshots, species naming, and preprocessing assumptions."
        )
    out = base.merge(retained.assign(__keep=True), on=["Latin", "Area"], how="inner").drop(columns="__keep")

    order = [
        "Latin", "Area", "CatchRegion", "Year", "target_year", "covariate_year",
        "biomass_index_kgph", "log1p_biomass_index", "n_valid_hauls", "n_positive_hauls",
        "occurrence_fraction", "mean_positive_haul_kgph",
        "catch_lag1_tons_reported", "catch_lag1_tons_strict", "log1p_catch_lag1_reported",
        "catch_lag1_source", "catch_lag1_confidential_flag", "catch_lag1_historical_partial_flag",
        "sst_lag1_footprint_c", "catch_tons_reported", "catch_tons_strict", "catch_source",
        "catch_confidential_flag", "catch_historical_partial_flag", "sst_footprint_c",
    ]
    out = out[order].sort_values(["Latin", "Area", "Year"]).reset_index(drop=True)
    return out, screen


def main() -> None:
    p = argparse.ArgumentParser(description="Merge reconstructed biomass, catch, and SST and apply the frozen FoCAST panel screen.")
    p.add_argument("--biomass", required=True)
    p.add_argument("--catch", required=True)
    p.add_argument("--sst", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--screen-out", required=True)
    p.add_argument("--start-year", type=int, default=1983)
    p.add_argument("--end-year", type=int, default=2024)
    p.add_argument("--screen-start", type=int, default=1983)
    p.add_argument("--screen-end", type=int, default=2018)
    p.add_argument("--expect-series", type=int, default=224)
    p.add_argument("--no-assert-series-count", action="store_true")
    args = p.parse_args()
    expected = None if args.no_assert_series_count else args.expect_series
    out, screen = build_panel(
        args.biomass, args.catch, args.sst,
        start_year=args.start_year, end_year=args.end_year,
        screen_start=args.screen_start, screen_end=args.screen_end,
        expect_series=expected,
    )
    # index=True reproduces the legacy panel's explicit leading index column.
    out.to_csv(ensure_parent(args.out), index=True, index_label="index")
    screen.to_csv(ensure_parent(args.screen_out), index=False)
    print(f"wrote {len(out):,} panel rows ({out[['Latin','Area']].drop_duplicates().shape[0]} series) to {args.out}")
    print(f"wrote panel-screen audit to {args.screen_out}")


if __name__ == "__main__":
    main()
