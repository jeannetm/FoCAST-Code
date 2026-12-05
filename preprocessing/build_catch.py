from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .common import clean_text, ensure_parent, find_column, parse_numeric_token, read_tables


DEFAULT_SPECIES_MAP = Path(__file__).with_name("species_code_mapping.csv")


def _region(value: object) -> str | None:
    # ICES divisions may appear as 27.4.a, 27.4a, or similar punctuation variants.
    text = re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())
    if text.endswith(("iva", "ivb", "ivc")):
        return text[-1]
    m = re.search(r"(?:27)?4([abc])$", text)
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


def _load_species_map(path: str | Path) -> pd.DataFrame:
    m = pd.read_csv(path)
    code_col = find_column(m, ["SpeciesCode", "Code", "ASFISCode", "Species"])
    latin_col = find_column(m, ["Latin", "ScientificName", "Scientific name"])
    hist_col = find_column(m, ["HistoricalName", "Historical name", "CommonName", "Common name"])
    out = m[[code_col, latin_col, hist_col]].copy()
    out.columns = ["SpeciesCode", "Latin", "HistoricalName"]
    out["SpeciesCode"] = clean_text(out["SpeciesCode"]).str.upper()
    out["Latin"] = clean_text(out["Latin"])
    out["HistoricalName"] = clean_text(out["HistoricalName"])
    if out["SpeciesCode"].duplicated().any() or out["Latin"].duplicated().any() or out["HistoricalName"].duplicated().any():
        raise ValueError("Species mapping must be one-to-one across ICES code, historical name, and Latin name")
    return out


def _prepare_source(
    df: pd.DataFrame,
    source: str,
    start_year: int,
    end_year: int,
    species_map: pd.DataFrame,
) -> pd.DataFrame:
    long = _to_long(df)
    scientific_col = find_column(long, ["ScientificName", "Scientific name", "Latin", "TaxonName"], required=False)
    species_col = find_column(long, ["Species", "SpeciesCode", "Code"], required=scientific_col is None)
    area_col = find_column(long, ["Area", "Division", "ICESArea", "Subarea"])
    country_col = find_column(long, ["Country", "CountryCode", "ReportingCountry", "Flag"], required=False)

    if scientific_col is not None:
        long["Latin"] = clean_text(long[scientific_col])
        long = long[long["Latin"].isin(species_map["Latin"])].copy()
    elif source == "historical_1950_2010":
        long["HistoricalName"] = clean_text(long[species_col])
        long = long.merge(species_map, on="HistoricalName", how="inner", validate="many_to_one")
    else:
        long["SpeciesCode"] = clean_text(long[species_col]).str.upper()
        long = long.merge(species_map, on="SpeciesCode", how="inner", validate="many_to_one")

    long["Region"] = long[area_col].map(_region)
    long["Year"] = pd.to_numeric(long["Year"], errors="coerce")
    long = long[long["Region"].notna() & long["Year"].between(start_year, end_year)].copy()
    def parse_source_value(v: object) -> tuple[float, bool, bool]:
        # In the historical ICES table, "-" denotes a reported zero while "."
        # denotes a missing country cell. The frozen panel preserves that
        # distinction; <0.5 is represented by 0.25 tonnes.
        if source == "historical_1950_2010" and str(v).strip() in {"-", "--"}:
            return 0.0, False, False
        return parse_numeric_token(v, lt_half_value=0.25)

    parsed = long["raw_value"].map(parse_source_value)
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


def build_catch(
    historical_paths: list[str],
    official_paths: list[str],
    *,
    species_map_path: str | Path = DEFAULT_SPECIES_MAP,
    start_year: int = 1982,
    end_year: int = 2024,
) -> pd.DataFrame:
    species_map = _load_species_map(species_map_path)
    hist_raw = read_tables(historical_paths)
    off_raw = read_tables(official_paths)
    hist = _prepare_source(hist_raw, "historical_1950_2010", start_year, min(end_year, 2010), species_map)
    off = _prepare_source(off_raw, "official_2006_2024", max(start_year, 2006), end_year, species_map)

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
    p.add_argument("--species-map", default=str(DEFAULT_SPECIES_MAP), help="Mapping between official ICES codes, historical common names, and Latin names.")
    p.add_argument("--out", required=True)
    p.add_argument("--start-year", type=int, default=1982)
    p.add_argument("--end-year", type=int, default=2024)
    args = p.parse_args()
    out = build_catch(
        args.historical,
        args.official,
        species_map_path=args.species_map,
        start_year=args.start_year,
        end_year=args.end_year,
    )
    out.to_csv(ensure_parent(args.out), index=False)
    print(f"wrote {len(out):,} catch rows to {args.out}")


if __name__ == "__main__":
    main()
