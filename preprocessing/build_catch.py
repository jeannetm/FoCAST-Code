from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .common import clean_text, ensure_parent, find_column, parse_numeric_token, read_tables


REGION_SUFFIX = {"4a": "a", "4b": "b", "4c": "c"}


def _region(value: object) -> str | None:
    text = str(value).lower().replace(" ", "").replace("_", "")
    text = text.replace("ices", "").replace("division", "").replace("div.", "")
    for suffix, region in REGION_SUFFIX.items():
        if text.endswith(suffix) or text.endswith("27." + suffix) or text.endswith("27" + suffix):
            return region
    m = re.search(r"(?:27\.)?4([abc])$", text)
    return m.group(1) if m else None


def _to_long(df: pd.DataFrame) -> pd.DataFrame:
    year_col = find_column(df, ["Year"], required=False)
    if year_col is not None:
        value_col = find_column(df, ["Catches", "Catch", "Value", "Quantity", "Tonnes", "Tons", "NominalCatch"])
        id_cols = [c for c in df.columns if c not in {year_col, value_col}]
        out = df[id_cols + [year_col, value_col]].rename(columns={year_col: "Year", value_col: "raw_value"})
        return out
    year_cols = [c for c in df.columns if re.fullmatch(r"(?:19|20)\d{2}", str(c).strip())]
    if not year_cols:
        raise KeyError("Could not find a Year column or four-digit year columns in catch table")
    id_cols = [c for c in df.columns if c not in year_cols]
    return df.melt(id_vars=id_cols, value_vars=year_cols, var_name="Year", value_name="raw_value")


def _prepare_source(df: pd.DataFrame, source: str, start_year: int, end_year: int) -> pd.DataFrame:
    long = _to_long(df)
    species_col = find_column(long, ["Species", "ScientificName", "Scientific name", "Latin", "TaxonName"])
    area_col = find_column(long, ["Area", "Division", "ICESArea", "Subarea"])
    country_col = find_column(long, ["Country", "CountryCode", "ReportingCountry", "Flag"], required=False)

    long["Latin"] = clean_text(long[species_col])
    long["Region"] = long[area_col].map(_region)
    long["Year"] = pd.to_numeric(long["Year"], errors="coerce")
    long = long[long["Region"].notna() & long["Year"].between(start_year, end_year)].copy()
    parsed = long["raw_value"].map(lambda v: parse_numeric_token(v, lt_half_value=0.25))
    long["value"] = parsed.map(lambda x: x[0])
    long["is_missing"] = parsed.map(lambda x: x[1])
    long["is_confidential"] = parsed.map(lambda x: x[2])
    long["country_cell"] = clean_text(long[country_col]) if country_col else long.index.astype(str)

    rows: list[dict[str, object]] = []
    for (latin, region, year), g in long.groupby(["Latin", "Region", "Year"], sort=False):
        observed = g.loc[~g["is_missing"], "value"]
        n_cells = g["country_cell"].nunique(dropna=False)
        n_observed = int((~g["is_missing"]).sum())
        n_missing = int(g["is_missing"].sum())
        n_conf = int(g["is_confidential"].sum())
        reported = observed.sum(min_count=1) if n_observed else np.nan
        strict = reported
        if source == "official_2006_2024" and n_conf:
            # The frozen panel kept confidential zeroes in the reported series
            # but exposed a strict variant with confidential aggregates missing.
            strict = np.nan
        rows.append({
            "Latin": latin,
            "Region": region,
            "Year": int(year),
            "catch_reported_tons": reported,
            "catch_strict_tons": strict,
            "n_country_cells": n_cells,
            "n_observed_cells": n_observed,
            "n_missing_cells": n_missing,
            "n_confidential_cells": n_conf,
            "catch_confidential_flag": bool(n_conf),
            "catch_historical_partial_flag": bool(source == "historical_1950_2010" and n_missing),
            "catch_source": source,
        })
    return pd.DataFrame(rows)


def build_catch(historical_paths: list[str], official_paths: list[str], *, start_year: int = 1982, end_year: int = 2024) -> pd.DataFrame:
    hist_raw = read_tables(historical_paths)
    off_raw = read_tables(official_paths)
    hist = _prepare_source(hist_raw, "historical_1950_2010", start_year, min(end_year, 2010))
    off = _prepare_source(off_raw, "official_2006_2024", max(start_year, 2006), end_year)

    # Frozen precedence: historical source through 2005, official source from 2006.
    hist = hist[hist["Year"].le(2005)].copy()
    off = off[off["Year"].ge(2006)].copy()
    out = pd.concat([hist, off], ignore_index=True, sort=False)
    out = out.rename(columns={"Region": "CatchRegion", "catch_reported_tons": "catch_tons_reported", "catch_strict_tons": "catch_tons_strict"})
    if out.duplicated(["Latin", "CatchRegion", "Year"]).any():
        dup = out.loc[out.duplicated(["Latin", "CatchRegion", "Year"], keep=False), ["Latin", "CatchRegion", "Year"]]
        raise ValueError(f"Duplicate catch aggregates after source precedence:\n{dup.head(20)}")
    return out.sort_values(["Latin", "CatchRegion", "Year"]).reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Reconstruct annual ICES nominal catch series used by FoCAST.")
    p.add_argument("--historical", nargs="+", required=True, help="HistoricalLandings1950-2010 CSV/ZIP file(s).")
    p.add_argument("--official", nargs="+", required=True, help="OfficialNominalCatches CSV/ZIP file(s), through 2024 for the frozen study.")
    p.add_argument("--out", required=True)
    p.add_argument("--start-year", type=int, default=1982)
    p.add_argument("--end-year", type=int, default=2024)
    args = p.parse_args()
    out = build_catch(args.historical, args.official, start_year=args.start_year, end_year=args.end_year)
    out.to_csv(ensure_parent(args.out), index=False)
    print(f"wrote {len(out):,} catch rows to {args.out}")


if __name__ == "__main__":
    main()
