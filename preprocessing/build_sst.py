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


def _masked_bilinear_series(
    values: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    lat: float,
    lon: float,
    fill_threshold: float = -900.0,
) -> np.ndarray:
    """Bilinearly interpolate one point, renormalizing over finite ocean corners.

    The frozen FoCAST panel used this behavior at coastal points: if one or more
    ERSST grid corners are land/missing, their bilinear weights are discarded and
    the remaining ocean-corner weights are renormalized.
    """
    lon = lon % 360.0
    i1 = int(np.searchsorted(lats, lat))
    if i1 <= 0 or i1 >= len(lats):
        raise ValueError(f"Latitude {lat} lies outside the ERSST grid")
    i0 = i1 - 1

    j1 = int(np.searchsorted(lons, lon))
    j0 = j1 - 1
    if j1 >= len(lons):
        j1 = 0

    lat0, lat1 = float(lats[i0]), float(lats[i1])
    lon0 = float(lons[j0])
    lon1 = 360.0 if j1 == 0 else float(lons[j1])
    wy = (lat - lat0) / (lat1 - lat0)
    wx = (lon - lon0) / (lon1 - lon0)

    corner_weights = np.asarray([
        (1.0 - wy) * (1.0 - wx),
        (1.0 - wy) * wx,
        wy * (1.0 - wx),
        wy * wx,
    ], dtype=float)[:, None]

    corners = np.vstack([
        values[:, i0, j0],
        values[:, i0, j1],
        values[:, i1, j0],
        values[:, i1, j1],
    ]).astype(float)
    valid = np.isfinite(corners) & (corners > fill_threshold)
    numerator = np.sum(np.where(valid, corners, 0.0) * corner_weights, axis=0)
    denominator = np.sum(valid * corner_weights, axis=0)
    return np.divide(
        numerator,
        denominator,
        out=np.full(numerator.shape, np.nan, dtype=float),
        where=denominator > 0,
    )


def build_sst(
    ersst_path: str | Path,
    footprint_path: str | Path,
    *,
    start_year: int = 1982,
    end_year: int = 2024,
    variable: str = "sst",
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
    time_name = _coord_name(ds, ("time", "Time"))
    lat_name = _coord_name(ds, ("lat", "latitude", "Latitude"))
    lon_name = _coord_name(ds, ("lon", "longitude", "Longitude"))

    da = ds[variable].squeeze(drop=True)
    # Force canonical time-lat-lon order before converting to NumPy.
    da = da.transpose(time_name, lat_name, lon_name)
    times = pd.to_datetime(ds[time_name].values)
    lats = np.asarray(ds[lat_name].values, dtype=float)
    lons = np.asarray(ds[lon_name].values, dtype=float)
    values = np.asarray(da.values, dtype=float)

    mask = (times.year >= start_year) & (times.year <= end_year)
    times = times[mask]
    values = values[mask]

    point_rows: list[pd.DataFrame] = []
    for _, row in fp.iterrows():
        series = _masked_bilinear_series(
            values,
            lats,
            lons,
            float(row["ref_lat"]),
            float(row["ref_lon"]),
        )
        point_rows.append(pd.DataFrame({
            "Area": int(row["Area"]),
            "time": times,
            "sst_point_c": series,
            "area_weight": float(row["area_weight"]),
        }))

    points = pd.concat(point_rows, ignore_index=True)
    points["weighted_sst"] = points["sst_point_c"] * points["area_weight"]
    monthly = (
        points.groupby(["Area", "time"], as_index=False)
        .agg(
            weighted_sum=("weighted_sst", "sum"),
            available_weight=("area_weight", lambda s: float(s[points.loc[s.index, "sst_point_c"].notna()].sum())),
        )
    )
    monthly["sst_footprint_c"] = monthly["weighted_sum"] / monthly["available_weight"]
    monthly["Year"] = monthly["time"].dt.year
    out = (
        monthly.groupby(["Area", "Year"], as_index=False)["sst_footprint_c"]
        .mean()
        .sort_values(["Area", "Year"])
        .reset_index(drop=True)
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Reconstruct annual ERSSTv6 SST over the frozen DATRAS survey footprint.")
    p.add_argument("--ersst", required=True, help="ERSSTv6 monthly NetCDF, e.g. ersst.v6.1850-last.nc")
    p.add_argument("--footprint", default=str(Path(__file__).with_name("sst_footprint_frozen.csv")))
    p.add_argument("--out", required=True)
    p.add_argument("--start-year", type=int, default=1982)
    p.add_argument("--end-year", type=int, default=2024)
    p.add_argument("--variable", default="sst")
    args = p.parse_args()
    out = build_sst(
        args.ersst,
        args.footprint,
        start_year=args.start_year,
        end_year=args.end_year,
        variable=args.variable,
    )
    out.to_csv(ensure_parent(args.out), index=False)
    print(f"wrote {len(out):,} area-year SST rows to {args.out}")


if __name__ == "__main__":
    main()
