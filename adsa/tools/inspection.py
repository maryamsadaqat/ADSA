"""Inspection tool = the OBSERVE step of the agent loop.

It looks at the dataset and returns a plain Python dictionary (a 'report card')
describing what it found. Later, the AI model (Qwen3-8B) will read this report
and decide what to do next. This tool does NOT change the data.
"""
import re
import warnings

import numpy as np
import pandas as pd

from adsa import config
from adsa.ingestion import DatasetState


def _column_kind(series: pd.Series) -> str:
    """Rough type of a column: numeric, categorical, datetime, or boolean."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "categorical"


def looks_like_date_text(series: pd.Series) -> bool:
    """True if a text column mostly contains values that can be read as dates."""
    vals = series.dropna().astype(str)
    if len(vals) == 0 or pd.api.types.is_numeric_dtype(series):
        return False
    sample = vals.sample(min(len(vals), 200), random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce")
    return parsed.notna().mean() >= config.DATE_PARSE_MIN_SHARE and sample.str.contains(r"[-/:]").mean() > 0.9


def looks_like_numeric_id(name: str, series: pd.Series) -> bool:
    """Whole-number column, every value different, and either a running 1,2,3.. sequence or an ID-like name."""
    if not pd.api.types.is_integer_dtype(series) or series.isna().any():
        return False
    if series.nunique() != len(series):
        return False
    name_hint = any(re.search(rf"(^|_|\b){h}($|_|\b)", name.lower()) for h in config.ID_NAME_HINTS)
    s = series.sort_values().to_numpy()
    sequence = len(s) > 1 and bool((np.diff(s) == 1).all())
    return name_hint or sequence


def outlier_pct(series: pd.Series) -> float:
    """Percent of values outside the IQR fences."""
    s = series.dropna()
    if len(s) < 4:
        return 0.0
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return 0.0
    lo, hi = q1 - config.OUTLIER_IQR_FACTOR * iqr, q3 + config.OUTLIER_IQR_FACTOR * iqr
    return round(100 * float(((s < lo) | (s > hi)).mean()), 2)


def name_words(name: str) -> list:
    """'patient_Age' / 'AgeYears' -> ['patient', 'age', 'years']"""
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name))
    return [w for w in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if w]


def valid_range_for(name: str):
    """Return (min, max) if the column name suggests a known valid range, else None."""
    lo = hi = None
    found = False
    for w in name_words(name):
        if w in config.VALID_RANGE_HINTS:
            a, b = config.VALID_RANGE_HINTS[w]
            found = True
            lo = a if lo is None else (max(lo, a) if a is not None else lo)
            hi = b if hi is None else (min(hi, b) if b is not None else hi)
    return (lo, hi) if found else None


def count_invalid(name: str, series: pd.Series) -> int:
    rng = valid_range_for(name)
    if rng is None or series.nunique() <= 2:   # skip 0/1 flag columns
        return 0
    lo, hi = rng
    bad = pd.Series(False, index=series.index)
    if lo is not None:
        bad |= series < lo
    if hi is not None:
        bad |= series > hi
    return int(bad.sum())


def extreme_count(series: pd.Series) -> int:
    """Number of values beyond 3 x IQR: so far out they are probably errors."""
    s = series.dropna()
    if len(s) < 4:
        return 0
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return 0
    f = config.OUTLIER_EXTREME_FACTOR
    return int(((s < q1 - f * iqr) | (s > q3 + f * iqr)).sum())


def detect_target_type(series: pd.Series) -> str:
    """Decide if predicting this column is classification or regression."""
    n_unique = series.nunique(dropna=True)
    if not pd.api.types.is_numeric_dtype(series):
        return "classification"
    if n_unique <= config.CLASSIFICATION_MAX_UNIQUE:
        return "classification"
    return "regression"


def inspect_dataset(state: DatasetState) -> dict:
    """Examine the current data and return a structured report."""
    df = state.df
    n_rows, n_cols = df.shape
    report = {"shape": {"rows": n_rows, "columns": n_cols}, "columns": {}, "issues": []}

    for col in df.columns:
        s = df[col]
        n_missing = int(s.isna().sum())
        missing_pct = round(100 * n_missing / n_rows, 2)
        n_unique = int(s.nunique(dropna=True))
        kind = _column_kind(s)
        if kind == "categorical" and col != state.target and looks_like_date_text(s):
            kind = "datetime_text"
        info = {
            "dtype": str(s.dtype),
            "kind": kind,
            "missing": n_missing,
            "missing_pct": missing_pct,
            "unique": n_unique,
        }
        if info["kind"] == "numeric":
            info.update({
                "mean": round(float(s.mean()), 3),
                "std": round(float(s.std()), 3),
                "min": float(s.min()),
                "max": float(s.max()),
                "skew": round(float(s.skew()), 3),
                "outlier_pct": outlier_pct(s),
                "extreme_count": extreme_count(s),
                "invalid_count": count_invalid(col, s) if col != state.target else 0,
            })
            if col != state.target and looks_like_numeric_id(col, s):
                info["kind"] = "numeric_id"
        elif info["kind"] == "categorical":
            info["top_values"] = {str(k): int(v) for k, v in s.value_counts().head(5).items()}
        report["columns"][col] = info

        # ---- flag problems ----
        if missing_pct > config.HIGH_MISSING_PCT:
            report["issues"].append(f"'{col}': SEVERE missing values ({missing_pct}%).")
        elif n_missing > 0:
            report["issues"].append(f"'{col}': {n_missing} missing values ({missing_pct}%).")
        if info["kind"] == "categorical" and col != state.target \
                and n_unique / n_rows > config.HIGH_CARDINALITY_RATIO:
            report["issues"].append(f"'{col}': almost every value is unique -> likely an ID column; consider dropping.")
        if info["kind"] == "numeric_id":
            report["issues"].append(f"'{col}': whole numbers, all different (row number / ID) -> likely an ID column; consider dropping.")
        if info["kind"] == "datetime_text":
            report["issues"].append(f"'{col}': dates stored as text -> convert to a date and extract year/month/day.")
        if info.get("invalid_count", 0) > 0:
            lo, hi = valid_range_for(col)
            report["issues"].append(f"'{col}': {info['invalid_count']} IMPOSSIBLE value(s) outside the valid range "
                                    f"[{lo}, {hi}] (e.g. min {info['min']}, max {info['max']}).")
        elif info["kind"] == "numeric" and info.get("extreme_count", 0) > 0 and col != state.target and col not in state.outliers_done and col not in state.protected:
            report["issues"].append(f"'{col}': {info['extreme_count']} extreme value(s) far outside the normal range (possible data errors).")
        if info["kind"] == "numeric" and info.get("outlier_pct", 0) >= config.OUTLIER_ACT_PCT and col not in state.outliers_done and col not in state.protected:
            report["issues"].append(f"'{col}': {info['outlier_pct']}% outliers (IQR rule).")
        if n_unique <= 1:
            report["issues"].append(f"'{col}': constant column (carries no information).")

    if state.fingerprint is not None and len(state.fingerprint) == len(df):
        n_dupes = int(state.fingerprint.duplicated().sum())      # judged on the full original row
    else:
        n_dupes = int(df.duplicated().sum())
    report["duplicate_rows"] = n_dupes
    if n_dupes:
        report["issues"].append(f"{n_dupes} duplicate rows.")

    # ---- target analysis ----
    if state.target:
        t = df[state.target]
        t_type = detect_target_type(t)
        target_info = {"name": state.target, "problem_type": t_type}
        if t_type == "classification":
            counts = t.value_counts(dropna=True)
            ratio = round(float(counts.max() / counts.min()), 2) if len(counts) > 1 else 1.0
            target_info.update({
                "class_counts": {str(k): int(v) for k, v in counts.items()},
                "imbalance_ratio": ratio,
                "is_imbalanced": ratio > config.IMBALANCE_RATIO,
            })
            if ratio > config.IMBALANCE_RATIO:
                report["issues"].append(
                    f"Target '{state.target}' is imbalanced (majority/minority = {ratio}).")
        else:
            target_info.update({"mean": round(float(t.mean()), 3), "std": round(float(t.std()), 3),
                                "skew": round(float(t.skew()), 3)})
        if t.isna().any():
            report["issues"].append(f"Target '{state.target}' has {int(t.isna().sum())} missing values.")
        report["target"] = target_info

    state.record("inspect_dataset", f"Found {len(report['issues'])} issue(s).")
    return report


def format_report(report: dict) -> str:
    """Turn the report dictionary into readable text (for the console now, Streamlit later)."""
    lines = [f"Shape: {report['shape']['rows']} rows x {report['shape']['columns']} columns", ""]
    lines.append(f"{'column':<20}{'kind':<16}{'missing%':<10}{'unique':<8}")
    for name, c in report["columns"].items():
        lines.append(f"{name:<20}{c['kind']:<16}{c['missing_pct']:<10}{c['unique']:<8}")
    if "target" in report:
        t = report["target"]
        lines += ["", f"Target: {t['name']}  ->  {t['problem_type'].upper()}"]
        if "class_counts" in t:
            lines.append(f"  class counts: {t['class_counts']}  (imbalance ratio {t['imbalance_ratio']})")
    lines += ["", "ISSUES FOUND:"]
    lines += [f"  - {i}" for i in report["issues"]] or ["  none"]
    return "\n".join(lines)
