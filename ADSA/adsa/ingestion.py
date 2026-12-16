"""Ingestion layer: load a CSV/Excel file, validate it, and create the initial
dataset 'state' that the rest of the agent will work with.

Think of the STATE as the agent's notebook: it always holds the current
version of the data plus a log of everything that has happened so far.
"""
import csv
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from adsa import config


class DatasetError(Exception):
    """Raised when the uploaded file cannot be used (clear, human-readable message)."""


@dataclass
class DatasetState:
    df: pd.DataFrame                   # the data as it is RIGHT NOW (changes as agent cleans it)
    source_name: str                   # original file name
    goal: str = ""                     # user's goal, e.g. "predict customer churn"
    target: Optional[str] = None       # column we want to predict
    log: list = field(default_factory=list)   # decision log (used later in the report)
    target_mapping: dict = field(default_factory=dict)  # e.g. {'No': 0, 'Yes': 1} after encoding the target
    protected: set = field(default_factory=set)         # columns whose outliers the agent decided to KEEP
    outliers_done: set = field(default_factory=set)     # columns whose outliers were already treated (so the planner does not repeat itself)
    fingerprint: Optional[pd.Series] = None             # one value per ORIGINAL row (so duplicates are judged on the full original row,
                                                        # not on what is left after ID columns were dropped)

    def record(self, action: str, detail: str = "") -> None:
        """Add one line to the decision log."""
        self.log.append({"step": len(self.log) + 1, "action": action, "detail": detail})


def _blank_to_missing(df: pd.DataFrame):
    """Text cells that are empty or only spaces are really missing values. Also trims spaces."""
    n = 0
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s) \
                or pd.api.types.is_datetime64_any_dtype(s):
            continue
        stripped = s.astype("object").map(lambda v: v.strip() if isinstance(v, str) else v)
        blank = stripped.map(lambda v: isinstance(v, str) and v == "")
        n += int(blank.sum())
        stripped = stripped.where(~blank, np.nan)
        df[col] = stripped
    return df, n


# ---------------------------------------------------------------- robust file reading
_TEXT_SUFFIXES = {".csv", ".tsv", ".txt"}
_EXCEL_SUFFIXES = {".xlsx", ".xlsm", ".xls"}
SUPPORTED_SUFFIXES = sorted(_TEXT_SUFFIXES | _EXCEL_SUFFIXES)

_BOMS = [  # (byte-order mark, encoding). UTF-32 must be tested before UTF-16 (they share a prefix).
    (b"\xef\xbb\xbf", "utf-8-sig"),
    (b"\xff\xfe\x00\x00", "utf-32"), (b"\x00\x00\xfe\xff", "utf-32"),
    (b"\xff\xfe", "utf-16"), (b"\xfe\xff", "utf-16"),
]
# Tried in order. utf-8 is strict, so it only matches when the file really is utf-8.
# cp1252 is what Excel on Windows writes. latin-1 maps every byte, so it can never fail (last resort).
_FALLBACK_ENCODINGS = ["utf-8", "cp1252", "latin-1"]


def _detect_encoding(raw: bytes) -> str:
    """Pick a text encoding that decodes the WHOLE file without errors."""
    for bom, enc in _BOMS:
        if raw.startswith(bom):
            return enc
    for enc in _FALLBACK_ENCODINGS:
        try:
            raw.decode(enc)
            return enc
        except UnicodeDecodeError:
            continue
    return "latin-1"


def _detect_delimiter(text: str) -> str:
    """Comma, semicolon, tab or pipe. Many European Excel exports use semicolons."""
    sample = "\n".join(text[:65536].splitlines()[:50])
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        counts = {d: sample.count(d) for d in (",", ";", "\t", "|")}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else ","


def read_table(path, na_values=None) -> pd.DataFrame:
    """Read CSV / TSV / TXT / XLSX / XLSM / XLS into a DataFrame, whatever its encoding or delimiter.

    The real file type is decided by looking at the file's first bytes, not just its extension, so a
    renamed file (an Excel file called .csv, or the reverse) still works.
    """
    path = Path(path)
    na_values = config.MISSING_PLACEHOLDERS if na_values is None else na_values
    raw = path.read_bytes()
    if not raw.strip():
        raise DatasetError("The file is empty.")
    suffix = path.suffix.lower()

    is_xlsx = raw[:4] == b"PK\x03\x04"                       # .xlsx / .xlsm are zip files
    is_xls = raw[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"   # old binary .xls
    if is_xlsx or is_xls or suffix in _EXCEL_SUFFIXES:
        engine = "openpyxl" if is_xlsx else ("xlrd" if is_xls else None)
        try:
            return pd.read_excel(io.BytesIO(raw), na_values=na_values, engine=engine)
        except ImportError as exc:
            raise DatasetError("Reading old .xls files needs the 'xlrd' package: pip install xlrd") from exc
        except Exception as exc:
            if suffix in _EXCEL_SUFFIXES:
                raise DatasetError(f"Could not read the Excel file ({exc}).") from exc
            # not really Excel after all (e.g. a text file that happens to start with 'PK'): fall through

    if suffix not in _TEXT_SUFFIXES and suffix not in _EXCEL_SUFFIXES:
        raise DatasetError(f"Unsupported file type '{suffix}'. Please upload CSV or Excel.")

    encoding = _detect_encoding(raw)
    text = raw.decode(encoding, errors="replace")
    sep = "\t" if suffix == ".tsv" else _detect_delimiter(text)
    try:
        return pd.read_csv(io.StringIO(text), sep=sep, na_values=na_values, low_memory=False,
                           skipinitialspace=True, on_bad_lines="skip")
    except pd.errors.EmptyDataError as exc:
        raise DatasetError("The file has no readable rows.") from exc


def load_dataset(path, goal: str = "", target: Optional[str] = None) -> DatasetState:
    """Read a CSV or Excel file, run safety checks, return a DatasetState."""
    path = Path(path)

    if not path.exists():
        raise DatasetError(f"File not found: {path}")

    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > config.MAX_FILE_MB:
        raise DatasetError(f"File is {size_mb:.1f} MB; the limit is {config.MAX_FILE_MB} MB.")

    try:
        df = read_table(path)
    except DatasetError:
        raise
    except Exception as exc:  # corrupted file, etc.
        raise DatasetError(f"Could not read the file: {exc}") from exc

    df, n_blank = _blank_to_missing(df)

    if df.shape[0] < config.MIN_ROWS:
        raise DatasetError(f"Only {df.shape[0]} rows; need at least {config.MIN_ROWS}.")
    if df.shape[1] < config.MIN_COLUMNS:
        raise DatasetError(f"Only {df.shape[1]} column(s); need at least {config.MIN_COLUMNS}.")

    if target is not None and target not in df.columns:
        raise DatasetError(f"Target column '{target}' not found. Columns: {list(df.columns)}")

    state = DatasetState(df=df, source_name=path.name, goal=goal, target=target)
    try:
        state.fingerprint = pd.Series(pd.util.hash_pandas_object(df, index=False).to_numpy())
    except Exception:          # unhashable cell types: fall back to comparing the current columns
        state.fingerprint = None
    extra = f" Converted {n_blank} blank text cells to missing." if n_blank else ""
    state.record("load_dataset", f"Loaded {path.name}: {df.shape[0]} rows x {df.shape[1]} columns.{extra}")
    return state
