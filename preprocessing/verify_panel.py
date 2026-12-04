from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


FROZEN_SHA256 = "810f9f6ce0506c6204a064c4e34e83a59a4046a70975dbec483c85c911f6cda4"
REQUIRED_MODELING_COLUMNS = [
    "Latin", "Area", "CatchRegion", "Year", "log1p_biomass_index",
    "log1p_catch_lag1_reported", "catch_tons_reported",
    "sst_lag1_footprint_c", "sst_footprint_c",
]
KEY_COLUMNS = ["Latin", "Area", "Year"]


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def structural_checks(path: str | Path) -> dict[str, object]:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_MODELING_COLUMNS if c not in df.columns]
    n_series = df[["Latin", "Area"]].drop_duplicates().shape[0] if not missing else None
    years = sorted(pd.to_numeric(df["Year"], errors="coerce").dropna().astype(int).unique().tolist()) if "Year" in df else []
    complete_grid = bool(n_series == 224 and len(df) == 224 * 42 and years == list(range(1983, 2025))) if n_series is not None else False
    return {
        "rows": len(df),
        "series": n_series,
        "year_min": min(years) if years else None,
        "year_max": max(years) if years else None,
        "missing_required_columns": missing,
        "expected_complete_grid": complete_grid,
    }


def compare_shared(candidate_path: str | Path, reference_path: str | Path, atol: float = 1e-10) -> dict[str, object]:
    a = pd.read_csv(candidate_path)
    b = pd.read_csv(reference_path)
    common = [c for c in a.columns if c in b.columns and c not in {"index"}]
    if not all(c in common for c in KEY_COLUMNS):
        raise KeyError("Both candidate and reference need Latin, Area, Year")
    merged = a[common].merge(b[common], on=KEY_COLUMNS, how="outer", suffixes=("_candidate", "_reference"), indicator=True)
    report: dict[str, object] = {"row_key_match": bool((merged["_merge"] == "both").all()), "columns_compared": common}
    numeric_cols = [c for c in common if c not in KEY_COLUMNS and pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])]
    maxdiff: dict[str, float] = {}
    allclose = True
    for c in numeric_cols:
        x = merged[f"{c}_candidate"].to_numpy(dtype=float)
        y = merged[f"{c}_reference"].to_numpy(dtype=float)
        both_nan = np.isnan(x) & np.isnan(y)
        diff = np.abs(x - y)
        diff[both_nan] = 0.0
        finite = diff[np.isfinite(diff)]
        maxdiff[c] = float(finite.max()) if finite.size else 0.0
        if not np.allclose(x, y, atol=atol, rtol=0.0, equal_nan=True):
            allclose = False
    report["numeric_allclose"] = allclose
    report["max_abs_diff"] = maxdiff
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Verify a FoCAST panel structurally and against the frozen publication checksum.")
    p.add_argument("panel")
    p.add_argument("--reference", help="Optional frozen panel for shared-field numerical comparison.")
    p.add_argument("--atol", type=float, default=1e-10)
    args = p.parse_args()
    digest = sha256(args.panel)
    print(f"sha256={digest}")
    print(f"byte_exact_frozen_panel={digest == FROZEN_SHA256}")
    for key, value in structural_checks(args.panel).items():
        print(f"{key}={value}")
    if args.reference:
        result = compare_shared(args.panel, args.reference, atol=args.atol)
        print(f"row_key_match={result['row_key_match']}")
        print(f"numeric_allclose={result['numeric_allclose']}")
        for col, value in sorted(result["max_abs_diff"].items()):
            print(f"max_abs_diff[{col}]={value:.12g}")


if __name__ == "__main__":
    main()
