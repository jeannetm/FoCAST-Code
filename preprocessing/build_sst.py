from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ensure_parent


def _coord_name(ds, candidates: tuple[str, ...]) -> str:
    for name in candidates:
        if name in ds.coords or name in ds.variables:
            return name
    raise KeyError(f"Could not find coordinate among {candidates}; available: {list(ds.coords)}")


def build_sst(
    ersst_path: str | Path,
    footprint_path: str | Path,
    *,
    start_year: int = 1982,
    end_year: int = 2024,
    variable: str = "sst",
    interpolation: str = "linear",
) -> pd.DataFrame:
    try:
        import xarray as xr
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("xarray is required for SST preprocessing; install preprocessing/requirements.txt") from exc

    fp = pd.read_csv(footprint_path)
    required = {"Area", "ref_lat", "ref_lon", "area_weight"}
    missing = required - set(fp.columns)
    if missing:
        raise KeyError(f"Footprint is missing columns: {sorted(missing)}")
    if not np.allclose(fp.groupby("Area")["area_weight"].sum().to_numpy(), 1.0, atol=1e-10):
        raise ValueError("Footprint weights must sum to 1 within each area")

    ds = xr.open_dataset(ersst_path)
    if variable not in ds:
        raise KeyError(f"{variable!r} not present in ERSST file; variables: {list(ds.data_vars)}")
    time = _coord_name(ds, ("time", "Time"))
    lat = _coord_name(ds, ("lat", "latitude", "Latitude"))
    lon = _coord_name(ds, ("lon", "longitude", "Longitude"))
    da = ds[variable]

    # ERSST longitude grids are commonly 0..360. Convert footprint longitudes
    # to the dataset convention before spatial interpolation.
    lon_values = np.asarray(ds[lon].values, dtype=float)
    use_360 = np.nanmin(lon_values) >= 0 and np.nanmax(lon_values) > 180
    lons = fp["ref_lon"].to_numpy(dtype=float)
    if use_360:
        lons = np.mod(lons, 360.0)

    annual_parts: list[pd.DataFrame] = []
    for idx, row in fp.reset_index(drop=True).iterrows():
        point = da.interp({lat: float(row["ref_lat"]), lon: float(lons[idx])}, method=interpolation)
        point = point.sel({time: slice(f"{start_year}-01-01", f"{end_year}-12-31")})
        annual = point.groupby(f"{time}.year").mean(time, skipna=True)
        vals = pd.DataFrame({"Year": annual["year"].values.astype(int), "sst_point_c": annual.values.astype(float)})
        vals["Area"] = int(row["Area"])
        vals["area_weight"] = float(row["area_weight"])
        annual_parts.append(vals)
    points = pd.concat(annual_parts, ignore_index=True)
    points["weighted_sst"] = points["sst_point_c"] * points["area_weight"]
    out = points.groupby(["Area", "Year"], as_index=False).agg(
        sst_footprint_c=("weighted_sst", "sum"),
        weight_available=("area_weight", lambda s: float(s[points.loc[s.index, "sst_point_c"].notna()].sum())),
    )
    # All rectangles should be present for the North Sea footprint. If a land
    # mask causes a missing interpolated point, renormalize only if necessary.
    if (out["weight_available"] < 0.999999).any():
        num = points.loc[points["sst_point_c"].notna()].groupby(["Area", "Year"])["weighted_sst"].sum()
        den = points.loc[points["sst_point_c"].notna()].groupby(["Area", "Year"])["area_weight"].sum()
        adjusted = (num / den).rename("sst_adjusted").reset_index()
        out = out.drop(columns=["sst_footprint_c"]).merge(adjusted, on=["Area", "Year"], how="left").rename(columns={"sst_adjusted": "sst_footprint_c"})
    return out[["Area", "Year", "sst_footprint_c"]].sort_values(["Area", "Year"]).reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Reconstruct annual ERSSTv6 SST over the fixed DATRAS survey footprint.")
    p.add_argument("--ersst", required=True, help="ERSSTv6 monthly NetCDF, e.g. ersst.v6.1850-last.nc")
    p.add_argument("--footprint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--start-year", type=int, default=1982)
    p.add_argument("--end-year", type=int, default=2024)
    p.add_argument("--variable", default="sst")
    p.add_argument("--interpolation", choices=["linear", "nearest"], default="linear")
    args = p.parse_args()
    out = build_sst(args.ersst, args.footprint, start_year=args.start_year, end_year=args.end_year, variable=args.variable, interpolation=args.interpolation)
    out.to_csv(ensure_parent(args.out), index=False)
    print(f"wrote {len(out):,} area-year SST rows to {args.out}")


if __name__ == "__main__":
    main()
