from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import clean_text, ensure_parent, find_column, read_datras_exchange_hh, read_tables


AREA_TO_REGION = {1: "a", 2: "b", 3: "a", 4: "b", 5: "c", 6: "c", 7: "b"}


def _load_coefficients(path: str | Path) -> pd.DataFrame:
    coeff = pd.read_csv(path)
    species_col = find_column(coeff, ["Species", "Latin", "scientific_name"])
    a_col = find_column(coeff, ["FishBase a", "a"])
    b_col = find_column(coeff, ["FishBase b", "b"])
    out = coeff[[species_col, a_col, b_col]].copy()
    out.columns = ["Latin", "a", "b"]
    out["Latin"] = clean_text(out["Latin"])
    out["a"] = pd.to_numeric(out["a"], errors="coerce")
    out["b"] = pd.to_numeric(out["b"], errors="coerce")
    if out[["Latin", "a", "b"]].isna().any().any():
        raise ValueError("Coefficient table contains missing Species/a/b values")
    if out["Latin"].duplicated().any():
        raise ValueError("Coefficient table contains duplicate species names")
    return out


def build_biomass(
    datras_paths: list[str],
    coefficients_path: str,
    *,
    haul_paths: list[str] | None = None,
    footprint_path: str | Path | None = None,
    survey: str = "NS-IBTS",
    quarter: int = 1,
    start_year: int = 1983,
    end_year: int = 2024,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = read_tables(datras_paths)

    survey_col = find_column(raw, ["Survey"])
    year_col = find_column(raw, ["Year"])
    quarter_col = find_column(raw, ["Quarter"])
    area_col = find_column(raw, ["Area"])
    species_col = find_column(raw, ["Species", "Latin"])
    length_col = find_column(raw, ["LngtClass", "LngtClas", "LengthClass", "Length"])
    cpue_col = find_column(raw, ["CPUE_number_per_hour", "CPUE number per hour", "CPUE_number_hour"])
    lat_col = find_column(raw, ["ShootLat", "Latitude", "Lat"])
    lon_col = find_column(raw, ["ShootLong", "ShootLon", "Longitude", "Lon"])
    statrec_col = find_column(raw, ["SubArea", "StatRec", "StatisticalRectangle"])

    ship_col = find_column(raw, ["Ship", "Vessel"], required=False)
    gear_col = find_column(raw, ["Gear"], required=False)
    haul_col = find_column(raw, ["HaulNo", "Haul", "HaulNumber"], required=False)
    datetime_col = find_column(raw, ["DateTime", "Datetime", "Date"], required=False)

    df = raw.copy()
    df[year_col] = pd.to_numeric(df[year_col], errors="coerce")
    df[quarter_col] = pd.to_numeric(df[quarter_col], errors="coerce")
    df[area_col] = pd.to_numeric(df[area_col], errors="coerce")
    df = df[
        clean_text(df[survey_col]).str.upper().eq(survey.upper())
        & df[quarter_col].eq(quarter)
        & df[year_col].between(start_year, end_year)
        & df[area_col].isin(range(1, 8))
    ].copy()
    if df.empty:
        raise ValueError("No DATRAS rows remain after survey/quarter/year/area filtering")

    haul_parts = [survey_col, year_col, quarter_col]
    for optional in (ship_col, gear_col, haul_col, datetime_col):
        if optional and optional not in haul_parts:
            haul_parts.append(optional)
    if haul_col is None and datetime_col is None:
        raise KeyError("Need HaulNo/HaulNumber or DateTime to identify unique hauls")
    df["__haul_id"] = df[haul_parts].astype("string").fillna("").agg("|".join, axis=1)

    # The archived FoCAST inputs include a separate DATRAS unaggregated trawl/
    # biological download. When supplied, use it to enumerate all valid Q1 hauls
    # and their locations. Otherwise fall back to the CPUE-length table itself.
    # This matters because a zero-catch haul may have no species-length row.
    if haul_paths:
        h = read_datras_exchange_hh(haul_paths)
        hs = find_column(h, ["Survey"])
        hy = find_column(h, ["Year"])
        hq = find_column(h, ["Quarter"])
        ha = find_column(h, ["Area"], required=False)
        hlat = find_column(h, ["ShootLat", "Latitude", "Lat"])
        hlon = find_column(h, ["ShootLong", "ShootLon", "Longitude", "Lon"])
        hrect = find_column(h, ["SubArea", "StatRec", "StatisticalRectangle"])
        hvalid = find_column(h, ["HaulVal", "HaulValid", "HaulValidity"], required=False)
        hship = find_column(h, ["Ship", "Vessel"], required=False)
        hgear = find_column(h, ["Gear"], required=False)
        hhaul = find_column(h, ["HaulNo", "Haul", "HaulNumber"], required=False)
        hdate = find_column(h, ["DateTime", "Datetime", "Date"], required=False)
        h[hy] = pd.to_numeric(h[hy], errors="coerce")
        h[hq] = pd.to_numeric(h[hq], errors="coerce")
        if ha is None:
            if footprint_path is None:
                footprint_path = Path(__file__).with_name("sst_footprint_frozen.csv")
            fp = pd.read_csv(footprint_path)
            rect_to_area = (
                fp[["StatRec", "Area"]]
                .drop_duplicates()
                .set_index("StatRec")["Area"]
                .to_dict()
            )
            h["__Area"] = clean_text(h[hrect]).map(rect_to_area)
            ha = "__Area"
        h[ha] = pd.to_numeric(h[ha], errors="coerce")
        keep = (
            clean_text(h[hs]).str.upper().eq(survey.upper())
            & h[hq].eq(quarter)
            & h[hy].between(start_year, end_year)
            & h[ha].isin(range(1, 8))
        )
        if hvalid is not None:
            keep &= clean_text(h[hvalid]).str.upper().eq("V")
        h = h[keep].copy()
        hparts = [hs, hy, hq]
        for optional in (hship, hgear, hhaul, hdate):
            if optional and optional not in hparts:
                hparts.append(optional)
        if hhaul is None and hdate is None:
            raise KeyError("Haul-level data need HaulNo/HaulNumber or DateTime")
        h["__haul_id"] = h[hparts].astype("string").fillna("").agg("|".join, axis=1)
        haul_meta = (
            h[[hy, ha, "__haul_id", hrect, hlat, hlon]]
            .drop_duplicates([hy, ha, "__haul_id"])
            .rename(columns={hy: "Year", ha: "Area", hrect: "StatRec", hlat: "lat", hlon: "lon"})
        )
    else:
        haul_meta = (
            df[[year_col, area_col, "__haul_id", statrec_col, lat_col, lon_col]]
            .drop_duplicates([year_col, area_col, "__haul_id"])
            .rename(columns={year_col: "Year", area_col: "Area", statrec_col: "StatRec", lat_col: "lat", lon_col: "lon"})
        )
    haul_meta["lat"] = pd.to_numeric(haul_meta["lat"], errors="coerce")
    haul_meta["lon"] = pd.to_numeric(haul_meta["lon"], errors="coerce")
    haul_counts = haul_meta.groupby(["Year", "Area"], as_index=False)["__haul_id"].nunique().rename(columns={"__haul_id": "n_valid_hauls"})

    coeff = _load_coefficients(coefficients_path)
    species = coeff["Latin"].tolist()
    df["Latin"] = clean_text(df[species_col])
    df = df[df["Latin"].isin(species)].copy()
    df["length_mm"] = pd.to_numeric(df[length_col], errors="coerce")
    df["cpue_n_per_h"] = pd.to_numeric(df[cpue_col], errors="coerce")
    df = df.merge(coeff, on="Latin", how="inner", validate="many_to_one")
    df = df[df["length_mm"].gt(0) & df["cpue_n_per_h"].fillna(0).ge(0)].copy()

    # FishBase W=aL^b uses total length in cm and mass in grams.
    df["biomass_kgph_component"] = df["cpue_n_per_h"].fillna(0.0) * df["a"] * np.power(df["length_mm"] / 10.0, df["b"]) / 1000.0
    haul_species = (
        df.groupby([year_col, area_col, "__haul_id", "Latin"], as_index=False)["biomass_kgph_component"]
        .sum()
        .rename(columns={year_col: "Year", area_col: "Area", "biomass_kgph_component": "haul_biomass_kgph"})
    )
    positives = haul_species[haul_species["haul_biomass_kgph"].gt(0)].copy()
    pos_stats = positives.groupby(["Year", "Area", "Latin"], as_index=False).agg(
        n_positive_hauls=("__haul_id", "nunique"),
        positive_biomass_sum=("haul_biomass_kgph", "sum"),
        mean_positive_haul_kgph=("haul_biomass_kgph", "mean"),
    )

    grid = pd.MultiIndex.from_product(
        [species, range(1, 8), range(start_year, end_year + 1)],
        names=["Latin", "Area", "Year"],
    ).to_frame(index=False)
    out = grid.merge(haul_counts, on=["Year", "Area"], how="left").merge(pos_stats, on=["Year", "Area", "Latin"], how="left")
    out["n_positive_hauls"] = out["n_positive_hauls"].fillna(0).astype(int)
    out["positive_biomass_sum"] = out["positive_biomass_sum"].fillna(0.0)
    valid_hauls = pd.to_numeric(out["n_valid_hauls"], errors="coerce")
    has_hauls = valid_hauls.fillna(0).gt(0)
    out["occurrence_fraction"] = np.nan
    out.loc[has_hauls, "occurrence_fraction"] = out.loc[has_hauls, "n_positive_hauls"] / valid_hauls.loc[has_hauls]
    out["biomass_index_kgph"] = np.nan
    out.loc[has_hauls, "biomass_index_kgph"] = out.loc[has_hauls, "positive_biomass_sum"] / valid_hauls.loc[has_hauls]
    out["n_valid_hauls"] = valid_hauls.astype("Int64")
    out["mean_positive_haul_kgph"] = out["mean_positive_haul_kgph"].where(out["n_positive_hauls"].gt(0))
    out["log1p_biomass_index"] = np.log1p(out["biomass_index_kgph"])
    out["CatchRegion"] = out["Area"].map(AREA_TO_REGION)
    out = out[[
        "Latin", "Area", "CatchRegion", "Year", "biomass_index_kgph", "log1p_biomass_index",
        "n_valid_hauls", "n_positive_hauls", "occurrence_fraction", "mean_positive_haul_kgph",
    ]].sort_values(["Latin", "Area", "Year"]).reset_index(drop=True)

    # Fixed SST footprint recovered from the original build workbook: each
    # Area x StatRec point is the mean Q1 haul location across the build period;
    # rectangle weights are proportional to cos(latitude), normalized by area.
    footprint = haul_meta.dropna(subset=["StatRec", "lat", "lon"]).groupby(["Area", "StatRec"], as_index=False).agg(
        ref_lat=("lat", "mean"),
        ref_lon=("lon", "mean"),
        n_reference_hauls=("__haul_id", "nunique"),
        first_ref_year=("Year", "min"),
        last_ref_year=("Year", "max"),
    )
    footprint["area_weight_raw"] = np.cos(np.deg2rad(footprint["ref_lat"]))
    footprint["area_weight"] = footprint["area_weight_raw"] / footprint.groupby("Area")["area_weight_raw"].transform("sum")
    footprint = footprint.sort_values(["Area", "StatRec"]).reset_index(drop=True)
    return out, footprint


def main() -> None:
    p = argparse.ArgumentParser(description="Reconstruct DATRAS/FishBase biomass and the fixed SST footprint.")
    p.add_argument("--datras", nargs="+", required=True, help="DATRAS CPUE per length per hour and swept area CSV/ZIP file(s).")
    p.add_argument("--coefficients", required=True, help="Local FishBase coefficient CSV with Species, FishBase a, FishBase b.")
    p.add_argument("--haul-data", nargs="+", help="Optional extracted DATRAS unaggregated exchange CSV (HH+HL) used to enumerate all valid Q1 hauls.")
    p.add_argument("--footprint", default=str(Path(__file__).with_name("sst_footprint_frozen.csv")), help="Frozen StatRec-to-area footprint mapping used when HH data have no Area column.")
    p.add_argument("--out-biomass", required=True)
    p.add_argument("--out-footprint", required=True)
    p.add_argument("--survey", default="NS-IBTS")
    p.add_argument("--quarter", type=int, default=1)
    p.add_argument("--start-year", type=int, default=1983)
    p.add_argument("--end-year", type=int, default=2024)
    args = p.parse_args()
    biomass, footprint = build_biomass(
        args.datras, args.coefficients, haul_paths=args.haul_data, footprint_path=args.footprint, survey=args.survey, quarter=args.quarter,
        start_year=args.start_year, end_year=args.end_year,
    )
    biomass.to_csv(ensure_parent(args.out_biomass), index=False)
    footprint.to_csv(ensure_parent(args.out_footprint), index=False)
    print(f"wrote {len(biomass):,} biomass rows to {args.out_biomass}")
    print(f"wrote {len(footprint):,} footprint rectangles to {args.out_footprint}")


if __name__ == "__main__":
    main()
