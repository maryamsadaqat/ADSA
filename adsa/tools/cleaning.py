"""Action tools = the ACT step of the agent loop.

Each tool is a small function that changes the dataset in ONE specific way.
Rules every tool follows:
  1. It receives the shared DatasetState and edits state.df.
  2. It writes a line to the decision log (so the final report can explain it).
  3. It returns a short message saying exactly what it did.
  4. It refuses unsafe requests (unknown column, dropping the target...) by raising ToolError.
"""
import numpy as np
import pandas as pd

from adsa import config
from adsa.ingestion import DatasetState


class ToolError(Exception):
    """A tool was asked to do something invalid or unsafe."""


def _need_column(state: DatasetState, column: str) -> pd.Series:
    if column not in state.df.columns:
        raise ToolError(f"Column '{column}' does not exist. Available: {list(state.df.columns)}")
    return state.df[column]


def _done(state: DatasetState, action: str, message: str) -> str:
    state.record(action, message)
    return message


# ---------------------------------------------------------------- removing things
def drop_columns(state: DatasetState, columns: list, reason: str = "") -> str:
    """Remove columns that carry no useful information (IDs, constants, mostly empty)."""
    for c in columns:
        _need_column(state, c)
        if c == state.target:
            raise ToolError("Refusing to drop the target column.")
    state.df = state.df.drop(columns=list(columns))
    return _done(state, "drop_columns", f"Dropped {list(columns)}. Reason: {reason or 'not useful'}.")


def _fingerprint_ok(state: DatasetState) -> bool:
    return state.fingerprint is not None and len(state.fingerprint) == len(state.df)


def _keep_rows(state: DatasetState, keep) -> None:
    """Keep only the rows where `keep` is True, in the data AND in the fingerprint (they must stay aligned)."""
    keep = np.asarray(keep)
    fp_ok = _fingerprint_ok(state)
    state.df = state.df[keep].reset_index(drop=True)
    state.fingerprint = state.fingerprint[keep].reset_index(drop=True) if fp_ok else None


def drop_duplicates(state: DatasetState) -> str:
    """Remove rows that are exact copies of another ORIGINAL row.

    Judged on the full original row, so two different people who only look alike after an ID/name column was
    dropped are NOT treated as duplicates (that would silently delete real records)."""
    before = len(state.df)
    if _fingerprint_ok(state):
        keep = ~state.fingerprint.duplicated().to_numpy()
    else:
        keep = ~state.df.duplicated().to_numpy()
    _keep_rows(state, keep)
    return _done(state, "drop_duplicates", f"Removed {before - len(state.df)} duplicate rows.")


def drop_rows_missing_target(state: DatasetState) -> str:
    """Rows with no answer (empty target) cannot teach the model anything."""
    if not state.target:
        raise ToolError("No target column was set.")
    before = len(state.df)
    _keep_rows(state, state.df[state.target].notna().to_numpy())
    return _done(state, "drop_rows_missing_target", f"Removed {before - len(state.df)} rows with an empty target.")


# ---------------------------------------------------------------- filling gaps
def fill_missing(state: DatasetState, column: str, strategy: str = "auto") -> str:
    """Fill empty cells. strategy: auto | mean | median | mode | constant:<value>.

    auto = median for numbers (not pulled around by extreme values), most common value for text.
    """
    s = _need_column(state, column)
    n = int(s.isna().sum())
    if n == 0:
        return _done(state, "fill_missing", f"'{column}': nothing to fill.")
    numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    if strategy == "auto":
        strategy = "median" if numeric else "mode"
    if strategy in ("mean", "median") and not numeric:
        raise ToolError(f"'{column}' is not numeric; cannot use {strategy}.")
    if strategy == "mean":
        value = s.mean()
    elif strategy == "median":
        value = s.median()
    elif strategy == "mode":
        value = s.mode(dropna=True).iloc[0]
    elif strategy.startswith("constant:"):
        value = strategy.split(":", 1)[1]
        if numeric:
            value = float(value)
    else:
        raise ToolError(f"Unknown strategy '{strategy}'.")
    flag = ""
    pct = 100 * n / max(len(s), 1)
    flag_col = f"{column}_was_missing"
    if pct >= config.MISSING_FLAG_MIN_PCT and column != state.target and flag_col not in state.df.columns and n < len(s):
        state.df[flag_col] = s.isna().astype(int)            # being missing can itself be informative
        flag = f" Added '{flag_col}' (1 = was empty), because a missing value can carry information."
    state.df[column] = s.fillna(value)
    shown = round(float(value), 3) if numeric else value
    return _done(state, "fill_missing", f"'{column}': filled {n} empty cells with {strategy} = {shown}.{flag}")


# ---------------------------------------------------------------- dates
def convert_datetime(state: DatasetState, column: str) -> str:
    """Turn a text date into numbers a model can use: year, month, day, day-of-week."""
    s = _need_column(state, column)
    parsed = pd.to_datetime(s, errors="coerce")
    if parsed.notna().mean() < config.DATE_PARSE_MIN_SHARE:
        raise ToolError(f"'{column}' does not look like a date column.")
    df = state.df
    df[f"{column}_year"] = parsed.dt.year
    df[f"{column}_month"] = parsed.dt.month
    df[f"{column}_day"] = parsed.dt.day
    df[f"{column}_dayofweek"] = parsed.dt.dayofweek
    state.df = df.drop(columns=[column])
    return _done(state, "convert_datetime", f"'{column}': replaced by {column}_year, _month, _day, _dayofweek.")


# ---------------------------------------------------------------- impossible values
def handle_invalid_values(state: DatasetState, column: str, min_value=None, max_value=None) -> str:
    """Turn IMPOSSIBLE values (age 280, negative price) into missing, so they get filled like any gap.

    The valid range comes from the parameters, or else from the column name (see VALID_RANGE_HINTS).
    We do NOT clip these to the limit: 280 is not 'a very old person', it is a wrong entry.
    """
    from adsa.tools.inspection import valid_range_for
    s = _need_column(state, column)
    if not pd.api.types.is_numeric_dtype(s):
        raise ToolError(f"'{column}' is not numeric.")
    if column == state.target:
        raise ToolError("Refusing to change the target column.")
    lo, hi = min_value, max_value
    if lo is None and hi is None:
        rng = valid_range_for(column)
        if rng is None:
            raise ToolError(f"No valid range known for '{column}'; pass min_value / max_value.")
        lo, hi = rng
    bad = pd.Series(False, index=s.index)
    if lo is not None:
        bad |= s < lo
    if hi is not None:
        bad |= s > hi
    n = int(bad.sum())
    if n:
        examples = sorted(s[bad].unique().tolist())[:5]
        state.df[column] = s.mask(bad)
        if pd.api.types.is_integer_dtype(s):
            state.df[column] = state.df[column].astype("float64")
        return _done(state, "handle_invalid_values",
                     f"'{column}': {n} impossible value(s) {examples} outside [{lo}, {hi}] set to missing (to be filled).")
    return _done(state, "handle_invalid_values", f"'{column}': no values outside [{lo}, {hi}].")


# ---------------------------------------------------------------- outliers
def handle_outliers(state: DatasetState, column: str) -> str:
    """Pull extreme values back to the edge of the normal range (clipping, not deleting rows)."""
    s = _need_column(state, column)
    if not pd.api.types.is_numeric_dtype(s):
        raise ToolError(f"'{column}' is not numeric.")
    if column == state.target:
        raise ToolError("Refusing to change the target column.")
    if s.nunique() < config.OUTLIER_MIN_UNIQUE:
        state.outliers_done.add(column)
        return _done(state, "handle_outliers", f"'{column}': only {s.nunique()} distinct values (a count or category-like column), so nothing was clipped.")
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - config.OUTLIER_IQR_FACTOR * iqr, q3 + config.OUTLIER_IQR_FACTOR * iqr
    lo = min(lo, s.quantile(config.OUTLIER_CLIP_LOW_PCT))      # never cut real values inside the 1st..99th percentile
    hi = max(hi, s.quantile(config.OUTLIER_CLIP_HIGH_PCT))
    lo, hi = max(lo, s.min()), min(hi, s.max())   # report the real range, not an impossible fence
    n = int(((s < lo) | (s > hi)).sum())
    clipped = s.clip(lo, hi)
    if pd.api.types.is_integer_dtype(s):
        clipped = clipped.round().astype(s.dtype)
    state.df[column] = clipped
    state.outliers_done.add(column)
    return _done(state, "handle_outliers", f"'{column}': clipped {n} extreme values to [{lo:.2f}, {hi:.2f}].")


# ---------------------------------------------------------------- deliberate "do nothing"
def keep_as_is(state: DatasetState, column: str, reason: str = "") -> str:
    """Decide on purpose NOT to clip a column's outliers (extreme values may be the real signal).

    Example: 'amount' in fraud detection. The decision is logged and later cleaning rounds respect it.
    """
    s = _need_column(state, column)
    if not pd.api.types.is_numeric_dtype(s):
        raise ToolError(f"'{column}' is not numeric.")
    state.protected.add(column)
    return _done(state, "keep_as_is", f"'{column}': outliers kept on purpose. Reason: {reason or 'not given'}.")


# ---------------------------------------------------------------- encoding (text -> numbers)
def encode_categorical(state: DatasetState, column: str, method: str = "auto") -> str:
    """Models need numbers. method: auto | onehot | label.

    onehot = one 0/1 column per category (good for few categories)
    label  = one number per category (compact, for many categories)
    """
    s = _need_column(state, column)
    if column == state.target:
        raise ToolError("Use encode_target for the target column.")
    if pd.api.types.is_bool_dtype(s):
        state.df[column] = s.astype(int)
        return _done(state, "encode_categorical", f"'{column}': True/False -> 1/0.")
    if pd.api.types.is_numeric_dtype(s):
        raise ToolError(f"'{column}' is already numeric.")
    if s.isna().any():
        raise ToolError(f"'{column}' still has missing values; fill them first.")
    n_unique = s.nunique()
    if method == "auto":
        method = "onehot" if n_unique <= config.ONEHOT_MAX_UNIQUE else "label"
    if method == "onehot":
        two = n_unique == 2                       # two categories: one 0/1 column says it all (a second would be a mirror image)
        dummies = pd.get_dummies(s.astype(str), prefix=column, dtype=int, drop_first=two)
        state.df = pd.concat([state.df.drop(columns=[column]), dummies], axis=1)
        extra = " (two categories, so one 0/1 column is enough)" if two else ""
        return _done(state, "encode_categorical", f"'{column}': one-hot encoded into {dummies.shape[1]} column(s){extra}.")
    if method == "label":
        codes, uniques = pd.factorize(s.astype(str), sort=True)
        state.df[column] = codes
        return _done(state, "encode_categorical", f"'{column}': label encoded ({len(uniques)} categories -> 0..{len(uniques)-1}).")
    raise ToolError(f"Unknown method '{method}'.")


def encode_target(state: DatasetState) -> str:
    """If the target is text (e.g. 'fraud'/'legit'), turn it into 0,1,2... and remember the meaning."""
    if not state.target:
        raise ToolError("No target column was set.")
    t = state.df[state.target]
    if pd.api.types.is_numeric_dtype(t) and not pd.api.types.is_bool_dtype(t):
        return _done(state, "encode_target", f"Target '{state.target}' is already numeric.")
    if t.isna().any():
        raise ToolError("Target has missing values; run drop_rows_missing_target first.")
    text = t.astype(str)
    labels = sorted(text.unique())
    note = ""
    if len(labels) == 2:
        # Two classes: the class of interest (fraud, churn, yes...) becomes 1, so precision / recall / F1
        # later measure the right thing. Otherwise the rarer class becomes 1 if the data is imbalanced.
        hinted = [l for l in labels if l.strip().lower() in config.POSITIVE_LABEL_HINTS]
        counts = text.value_counts()
        if len(hinted) == 1:
            positive = hinted[0]
        elif counts.max() / counts.min() > config.IMBALANCE_RATIO:
            positive = counts.idxmin()
        else:
            positive = labels[1]
        order = [l for l in labels if l != positive] + [positive]
        mapping = {l: i for i, l in enumerate(order)}
        state.df[state.target] = text.map(mapping).astype(int)
        note = f" (1 = '{positive}', the class of interest)"
    else:
        codes, uniques = pd.factorize(text, sort=True)
        state.df[state.target] = codes
        mapping = {str(u): int(i) for i, u in enumerate(uniques)}
    state.target_mapping = {str(k): int(v) for k, v in mapping.items()}
    return _done(state, "encode_target", f"Target '{state.target}' encoded: {state.target_mapping}{note}.")


# ---------------------------------------------------------------- final safety check
def check_model_ready(state: DatasetState) -> dict:
    """Is the data now fit for model training? Returns {'ready': bool, 'problems': [...]}."""
    df, problems = state.df, []
    for c in df.columns:
        if df[c].isna().any():
            problems.append(f"'{c}' still has missing values.")
        if not pd.api.types.is_numeric_dtype(df[c]):
            problems.append(f"'{c}' is not numeric (type {df[c].dtype}).")
    if state.target and state.target not in df.columns:
        problems.append("Target column is missing.")
    if df.shape[1] < 2:
        problems.append("No feature columns left.")
    return {"ready": not problems, "problems": problems}
