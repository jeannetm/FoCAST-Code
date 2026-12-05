from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


MISSING_TEXT = {"", ".", "..", "...", "-", "--", "na", "n/a", "nan", "null", "none", "ns"}


def _read_csv_bytes(data: bytes, source: str) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(io.BytesIO(data), sep=None, engine="python", encoding=encoding)
        except Exception as exc:  # pragma: no cover - depends on upstream encoding
            last_error = exc
    raise RuntimeError(f"Could not parse CSV-like file {source}: {last_error}")


def read_tables(paths: Sequence[str | Path], *, csv_members_only: bool = True) -> pd.DataFrame:
    """Read and concatenate CSV-like files, including CSV members inside ZIP archives."""
    frames: list[pd.DataFrame] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(path)
        suffix = path.suffix.lower()
        if suffix == ".zip":
            with zipfile.ZipFile(path) as zf:
                members = [
                    m for m in zf.namelist()
                    if not m.endswith("/")
                    and not m.startswith("__MACOSX/")
                    and not Path(m).name.startswith("._")
                ]
                if csv_members_only:
                    members = [m for m in members if Path(m).suffix.lower() in {".csv", ".txt", ".tsv"}]
                if not members:
                    raise ValueError(f"No CSV-like files found in {path}")
                for member in members:
                    frame = _read_csv_bytes(zf.read(member), f"{path}!{member}")
                    frame["__source_file"] = f"{path.name}!{member}"
                    frames.append(frame)
        elif suffix in {".csv", ".txt", ".tsv"}:
            frame = _read_csv_bytes(path.read_bytes(), str(path))
            frame["__source_file"] = path.name
            frames.append(frame)
        else:
            raise ValueError(f"Unsupported tabular input: {path}")
    if not frames:
        raise ValueError("No input tables were read")
    return pd.concat(frames, ignore_index=True, sort=False)


def normalize_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def find_column(df: pd.DataFrame, aliases: Iterable[str], *, required: bool = True) -> str | None:
    normalized = {normalize_name(c): c for c in df.columns}
    for alias in aliases:
        key = normalize_name(alias)
        if key in normalized:
            return normalized[key]
    if required:
        raise KeyError(f"Could not find any of {list(aliases)} in columns: {list(df.columns)}")
    return None


def clean_text(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip()


def parse_numeric_token(value: object, *, lt_half_value: float = 0.25) -> tuple[float, bool, bool]:
    """Return (numeric value, is_missing, is_confidential).

    ICES historical catch tables use textual cells such as '<0.5'; the original
    FoCAST panel represented these cells by 0.25 t. Official tables may encode
    confidential zeroes as '0 c'.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan, True, False
    text = str(value).strip()
    low = text.lower()
    if low in MISSING_TEXT:
        return np.nan, True, False
    confidential = bool(re.search(r"(^|\s)c($|\s)", low)) or low.endswith(" c")
    compact = low.replace(" ", "")
    if compact.startswith("<"):
        try:
            threshold = float(compact[1:].replace(",", "."))
        except ValueError:
            threshold = 0.5
        if np.isclose(threshold, 0.5):
            return float(lt_half_value), False, confidential
        return threshold / 2.0, False, confidential
    cleaned = re.sub(r"[^0-9eE+\-.,]", "", text).replace(",", ".")
    if cleaned in {"", "+", "-", "."}:
        return np.nan, True, confidential
    return float(cleaned), False, confidential


def ensure_parent(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def read_datras_exchange_hh(paths: Sequence[str | Path]) -> pd.DataFrame:
    """Read the HH section from a DATRAS exchange-data CSV.

    DATRAS exchange downloads concatenate record types, each with its own
    header. The FoCAST source snapshot has an HH section followed by an HL
    header and rows, so a normal one-header CSV read would misparse the HL
    records as HH-shaped rows.
    """
    frames: list[pd.DataFrame] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.suffix.lower() != ".csv":
            raise ValueError(
                f"Expected an extracted DATRAS exchange CSV for --haul-data, got {path}. "
                "Extract the CSV member from any ZIP first."
            )
        second_header_line: int | None = None
        with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
            for lineno, line in enumerate(fh, start=1):
                if lineno > 1 and line.startswith("RecordType,"):
                    second_header_line = lineno
                    break
        if second_header_line is None:
            frame = pd.read_csv(path)
        else:
            frame = pd.read_csv(path, nrows=second_header_line - 2)
        frame = frame[frame["RecordType"].astype(str).eq("HH")].copy()
        frame["__source_file"] = path.name
        frames.append(frame)
    if not frames:
        raise ValueError("No DATRAS HH records were read")
    return pd.concat(frames, ignore_index=True, sort=False)
