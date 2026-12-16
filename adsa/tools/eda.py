"""EDA tools = the agent's way of LOOKING at the data (Step 4).

Two parts:
  1. compute_eda_facts(state)  -> plain numbers (class balance, strongest features, redundant pairs ...).
     The language model reads these facts; it never sees raw rows.
  2. chart tools -> each draws ONE picture (PNG) and returns a caption built from real numbers.

Every chart is drawn by ordinary code (matplotlib). The AI model only CHOOSES which charts to draw.
Colours follow a fixed, validated palette: class 0 = blue, class 1 = orange, class 2 = aqua ...
(the same class always has the same colour in every chart).
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # draw to files, no window needed
import matplotlib.pyplot as plt            # noqa: E402
from matplotlib.colors import LinearSegmentedColormap   # noqa: E402
from matplotlib.lines import Line2D        # noqa: E402
import numpy as np                         # noqa: E402
import pandas as pd                        # noqa: E402

from adsa import config                    # noqa: E402
from adsa.ingestion import DatasetState    # noqa: E402
from adsa.tools.cleaning import ToolError  # noqa: E402
from adsa.tools.inspection import detect_target_type   # noqa: E402

# ------------------------------------------------------------------ look & feel (dataviz rules)
SURFACE = "#fcfcfb"
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8984"       # primary / secondary / muted text
GRID = "#e7e6e2"                                        # hairline, recessive
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]  # fixed order
NEUTRAL_MID = "#f0efec"
DIVERGING = LinearSegmentedColormap.from_list("blue_red", [SERIES[0], NEUTRAL_MID, SERIES[7]])


def _fmt(v) -> str:
    """Compact number: 1234 -> 1.2K, 0.4567 -> 0.46."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    a = abs(v)
    if a >= 1e6:
        return f"{v / 1e6:.1f}M"
    if a >= 1e4:
        return f"{v / 1e3:.0f}K"
    if a >= 1e3:
        return f"{v / 1e3:.1f}K"
    if a >= 100:
        return f"{v:.0f}"
    if a >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def _val(v) -> str:
    """A feature value as text: 1.0 -> '1', 12.5 -> '12.5'."""
    v = float(v)
    return str(int(v)) if v.is_integer() else _fmt(v)


def _new_fig(w=7.0, h=4.2):
    fig, ax = plt.subplots(figsize=(w, h), dpi=config.EDA_DPI, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=0.8, linestyle="-")      # solid hairline, never dashed
    ax.set_axisbelow(True)
    return fig, ax


def _title(ax, text):
    ax.set_title(text, loc="left", color=INK, fontsize=11.5, fontweight="bold", pad=12)


def _labels(ax, x=None, y=None):
    if x:
        ax.set_xlabel(x, color=INK2, fontsize=9.5)
    if y:
        ax.set_ylabel(y, color=INK2, fontsize=9.5)


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name))[:60]


def _save(fig, out_dir, filename) -> str:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return filename


# ------------------------------------------------------------------ target helpers
def _target_info(state: DatasetState):
    """Return (kind, series, labels) for the target. kind: 'classification' | 'regression' | None."""
    if not state.target or state.target not in state.df.columns:
        return None, None, {}
    t = state.df[state.target]
    kind = detect_target_type(t)
    labels = {}
    if kind == "classification":
        inv = {v: k for k, v in (state.target_mapping or {}).items()}
        for code in sorted(t.dropna().unique(), key=lambda x: (str(type(x)), x)):
            labels[code] = str(inv.get(code, code))
    return kind, t, labels


def _class_color(index: int, n_classes: int) -> str:
    return SERIES[index] if n_classes <= config.EDA_MAX_CLASSES_COLORED else SERIES[0]


def _numeric_features(state: DatasetState) -> list:
    return [c for c in state.df.columns
            if c != state.target and pd.api.types.is_numeric_dtype(state.df[c]) and not pd.api.types.is_bool_dtype(state.df[c])]


def _need_feature(state, column):
    if column not in state.df.columns:
        raise ToolError(f"Column '{column}' does not exist.")
    if column == state.target:
        raise ToolError(f"'{column}' is the target; use the target chart for it.")
    if not pd.api.types.is_numeric_dtype(state.df[column]):
        raise ToolError(f"'{column}' is not numeric (EDA runs on the cleaned, encoded data).")


# ------------------------------------------------------------------ FACTS
def _mutual_info(X: pd.DataFrame, y: pd.Series, kind: str) -> dict:
    """How much each feature tells us about the target (any shape of relation, not only straight lines)."""
    try:
        from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
    except ImportError:
        return {}
    data = pd.concat([X, y.rename("__y__")], axis=1).dropna(subset=["__y__"])
    if len(data) > config.EDA_MI_MAX_ROWS:
        data = data.sample(config.EDA_MI_MAX_ROWS, random_state=0)
    Xs = data[X.columns].apply(lambda s: s.fillna(s.median())).fillna(0)
    ys = data["__y__"]
    if Xs.shape[1] == 0 or ys.nunique() < 2:
        return {}
    if kind == "regression":
        return _binned_mi(Xs, ys)
    try:
        vals = mutual_info_classif(Xs.to_numpy(dtype=float), ys.to_numpy(), random_state=0)
    except Exception:
        return {}
    return {c: float(v) for c, v in zip(Xs.columns, vals)}


def _binned_mi(X: pd.DataFrame, y: pd.Series, bins: int = 10) -> dict:
    """Mutual information for a NUMBER target: cut the target into deciles and wide features into 8 bands, then count.
    (The neighbour-based estimator over-rates features with many repeated values, e.g. it ranked 'sex' above 'bmi'.)"""
    from sklearn.metrics import mutual_info_score
    try:
        yb = pd.qcut(y, min(bins, max(2, y.nunique())), labels=False, duplicates="drop")
        out = {}
        for c in X.columns:
            s = X[c]
            xb = s if s.nunique() <= 10 else pd.qcut(s, 8, labels=False, duplicates="drop")
            out[c] = float(mutual_info_score(xb, yb))
        return out
    except Exception:
        return {}


def compute_eda_facts(state: DatasetState) -> dict:
    """Numbers about the cleaned data. Pure calculation: no charts, no AI."""
    df = state.df
    kind, t, labels = _target_info(state)
    feats = _numeric_features(state)
    facts = {"rows": int(len(df)), "features": len(feats), "problem_type": kind, "target": state.target,
             "goal": state.goal, "skipped_non_numeric": [c for c in df.columns if c != state.target and c not in feats]}

    # --- target
    if kind == "classification":
        counts = t.value_counts()
        total = int(counts.sum())
        facts["classes"] = {labels.get(k, str(k)): {"count": int(v), "pct": round(100 * v / total, 1)} for k, v in counts.sort_index().items()}
        if len(counts) == 2:
            pos_code = 1 if 1 in counts.index else counts.sort_index().index[-1]
            facts["class_of_interest"] = labels.get(pos_code, str(pos_code))
        if len(counts) > 1:
            facts["imbalance_ratio"] = round(float(counts.max() / counts.min()), 2)
            facts["class_balance"] = "imbalanced" if facts["imbalance_ratio"] > config.IMBALANCE_RATIO else "fairly balanced"
    elif kind == "regression":
        facts["target_stats"] = {"mean": round(float(t.mean()), 3), "median": round(float(t.median()), 3),
                                 "std": round(float(t.std()), 3), "min": float(t.min()), "max": float(t.max()),
                                 "skew": round(float(t.skew()), 3)}

    # --- per-feature signal
    per = {}
    for c in feats:
        s = df[c]
        per[c] = {"unique": int(s.nunique()), "skew": round(float(s.skew()), 3) if s.nunique() > 2 else 0.0,
                  "is_binary": bool(s.nunique() <= 2), "corr_with_target": None, "mutual_info": None}
    if kind and feats:
        y_num = t if pd.api.types.is_numeric_dtype(t) else pd.Series(pd.factorize(t)[0], index=t.index)
        use_corr = kind == "regression" or t.nunique() == 2
        if use_corr:
            for c in feats:
                r = df[c].corr(y_num)
                per[c]["corr_with_target"] = None if pd.isna(r) else round(float(r), 3)
        mi = _mutual_info(df[feats], y_num, kind)
        for c, v in mi.items():
            per[c]["mutual_info"] = round(v, 4)

    def strength(c):
        m, r = per[c]["mutual_info"], per[c]["corr_with_target"]
        return (m if m is not None else (abs(r) if r is not None else 0.0))
    ranked = sorted(feats, key=strength, reverse=True)
    facts["strength_metric"] = "mutual_info" if any(per[c]["mutual_info"] is not None for c in feats) else "abs_corr"
    facts["top_features"] = [{"name": c, **per[c]} for c in ranked[:config.EDA_MAX_FEATURES_IN_PROMPT]]
    facts["weak_features"] = [c for c in ranked[-3:]] if len(ranked) > 6 else []
    facts["_ranked"] = ranked                                  # internal (used by the chart tools / fallback planner)

    # --- redundant pairs
    pairs = []
    cols = ranked[:100]
    if len(cols) > 1:
        corr = df[cols].corr().abs()
        arr = corr.to_numpy()
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                v = arr[i, j]
                if np.isfinite(v) and v >= config.EDA_HIGH_CORR:
                    pairs.append({"a": cols[i], "b": cols[j], "abs_corr": round(float(v), 3)})
    pairs.sort(key=lambda p: -p["abs_corr"])
    facts["redundant_pairs"] = pairs[:config.EDA_MAX_PAIRS]

    # --- lopsided features
    skewed = [{"name": c, "skew": per[c]["skew"]} for c in feats
              if not per[c]["is_binary"] and abs(per[c]["skew"]) > config.EDA_SKEW_LIMIT]
    skewed.sort(key=lambda d: -abs(d["skew"]))
    facts["skewed_features"] = skewed[:8]

    # --- typical value of each strong feature per class (grounds statements such as "churners have shorter tenure")
    if kind == "classification" and t.nunique() <= config.EDA_MAX_CLASSES_COLORED:
        by_class = {}
        for c in ranked[:5]:
            if per[c]["is_binary"]:
                by_class[c] = {labels.get(k, str(k)): round(float(v), 3) for k, v in df.groupby(t)[c].mean().items()}
            else:
                by_class[c] = {labels.get(k, str(k)): round(float(v), 3) for k, v in df.groupby(t)[c].median().items()}
        facts["typical_value_by_class"] = by_class
        facts["typical_value_note"] = "median for numeric features, share of 1s for 0/1 features"
    return facts


def public_facts(facts: dict) -> dict:
    """Facts without internal helper keys (this is what is shown to the model and saved)."""
    return {k: v for k, v in facts.items() if not k.startswith("_")}


# ------------------------------------------------------------------ CHART TOOLS
def target_distribution(state, out_dir, facts=None, **_):
    kind, t, labels = _target_info(state)
    if kind is None:
        raise ToolError("No target column set, so there is no target to draw.")
    if kind == "classification":
        counts = t.value_counts().sort_index()
        n = len(counts)
        names = [labels.get(k, str(k)) for k in counts.index]
        vals = [int(v) for v in counts.values]
        colors = [_class_color(i, n) for i in range(n)]
        if n > config.EDA_MAX_CLASSES_COLORED:
            order = np.argsort(vals)[::-1]
            keep = list(order[:config.EDA_MAX_CLASSES_COLORED + 2])
            rest = sum(vals[i] for i in order[len(keep):])
            names = [names[i] for i in keep] + ([f"Other ({n - len(keep)} classes)"] if rest else [])
            vals = [vals[i] for i in keep] + ([rest] if rest else [])
            colors = [SERIES[0]] * len(vals)
        total = sum(vals)
        h = max(2.6, 0.55 * len(vals) + 1.4)
        fig, ax = _new_fig(7.0, h)
        y = np.arange(len(vals))[::-1]
        ax.barh(y, vals, height=0.5, color=colors)
        ax.set_yticks(y)
        ax.set_yticklabels(names, color=INK)
        ax.grid(axis="y", visible=False)
        for yi, v in zip(y, vals):
            ax.text(v + max(vals) * 0.015, yi, f"{v:,}  ({100 * v / total:.1f}%)", va="center", color=INK, fontsize=9)
        ax.set_xlim(0, max(vals) * 1.28)
        _title(ax, f"Target '{state.target}': how many rows in each class")
        _labels(ax, x="Rows")
        fname = _save(fig, out_dir, f"target_distribution.png")
        big, small = max(vals), min(vals)
        cap = (f"{names[int(np.argmax(vals))]} is the biggest class ({100 * big / total:.1f}% of rows); "
               f"the smallest has {100 * small / total:.1f}%. Imbalance ratio {big / max(small, 1):.1f} : 1.")
        return {"file": fname, "title": f"Target distribution ({state.target})", "caption": cap}
    fig, ax = _new_fig()
    ax.hist(t.dropna(), bins=30, color=SERIES[0], edgecolor=SURFACE, linewidth=1)
    med = float(t.median())
    ax.axvline(med, color=INK2, linewidth=1)
    ax.text(med, ax.get_ylim()[1] * 0.97, f" median {_fmt(med)}", color=INK2, fontsize=9, va="top")
    _title(ax, f"Target '{state.target}': distribution of values")
    _labels(ax, x=state.target, y="Rows")
    fname = _save(fig, out_dir, "target_distribution.png")
    return {"file": fname, "title": f"Target distribution ({state.target})",
            "caption": f"Median {_fmt(med)}, range {_fmt(float(t.min()))} to {_fmt(float(t.max()))}, skewness {_fmt(float(t.skew()))}."}


def feature_distribution(state, out_dir, column=None, facts=None, **_):
    _need_feature(state, column)
    s = state.df[column].dropna()
    fig, ax = _new_fig()
    if s.nunique() <= 2:
        vc = s.value_counts().sort_index()
        ax.bar([str(k) for k in vc.index], vc.values, width=0.4, color=SERIES[0])
        ax.grid(axis="x", visible=False)
        for i, v in enumerate(vc.values):
            ax.text(i, v, f"{int(v):,}", ha="center", va="bottom", color=INK, fontsize=9)
        cap = f"{100 * float(vc.iloc[-1]) / vc.sum():.1f}% of rows have the value {vc.index[-1]}."
    else:
        ax.hist(s, bins=min(30, max(8, int(np.sqrt(len(s))))), color=SERIES[0], edgecolor=SURFACE, linewidth=1)
        med = float(s.median())
        ax.axvline(med, color=INK2, linewidth=1)
        ax.text(med, ax.get_ylim()[1] * 0.97, f" median {_fmt(med)}", color=INK2, fontsize=9, va="top")
        cap = f"Median {_fmt(med)}, range {_fmt(float(s.min()))} to {_fmt(float(s.max()))}, skewness {_fmt(float(s.skew()))}."
    _title(ax, f"Distribution of '{column}'")
    _labels(ax, x=column, y="Rows")
    return {"file": _save(fig, out_dir, f"feature_distribution_{_safe(column)}.png"),
            "title": f"Distribution of {column}", "caption": cap}


def feature_vs_target(state, out_dir, column=None, facts=None, **_):
    _need_feature(state, column)
    kind, t, labels = _target_info(state)
    if kind is None:
        raise ToolError("No target column set.")
    s = state.df[column]
    low = s.nunique() <= 10
    df = pd.DataFrame({"x": s, "y": t}).dropna()

    if kind == "classification":
        classes = sorted(df["y"].unique())
        n = len(classes)
        if n > config.EDA_MAX_CLASSES_COLORED:
            raise ToolError(f"Target has {n} classes; this chart supports at most {config.EDA_MAX_CLASSES_COLORED}.")
        names = [labels.get(c, str(c)) for c in classes]
        if low and n == 2:                              # rate of the class of interest per feature value
            pos = 1 if 1 in classes else classes[-1]
            g = df.assign(hit=(df["y"] == pos)).groupby("x")["hit"].agg(["mean", "size"])
            fig, ax = _new_fig(7.0, 4.2)
            xs = np.arange(len(g))
            ax.bar(xs, g["mean"] * 100, width=0.4, color=SERIES[classes.index(pos)])
            ax.set_xticks(xs)
            ax.set_xticklabels([_val(v) for v in g.index], color=INK)
            ax.grid(axis="x", visible=False)
            for xi, (m, k) in zip(xs, zip(g["mean"], g["size"])):
                ax.text(xi, m * 100, f"{100 * m:.1f}%\n(n={int(k):,})", ha="center", va="bottom", color=INK, fontsize=8.5)
            ax.set_ylim(0, max(g["mean"] * 100) * 1.3 + 1)
            _title(ax, f"'{labels.get(pos, pos)}' rate for each value of '{column}'")
            _labels(ax, x=column, y=f"% of rows that are '{labels.get(pos, pos)}'")
            hi, lo = g["mean"].idxmax(), g["mean"].idxmin()
            cap = (f"'{labels.get(pos, pos)}' rate is {100 * g['mean'].max():.1f}% when {column} = {_val(hi)} "
                   f"and {100 * g['mean'].min():.1f}% when {column} = {_val(lo)}.")
            return {"file": _save(fig, out_dir, f"feature_vs_target_{_safe(column)}.png"),
                    "title": f"{column} vs {state.target}", "caption": cap}
        data = [df.loc[df["y"] == c, "x"].to_numpy() for c in classes]
        fig, ax = _new_fig(7.0, 4.2)
        bp = ax.boxplot(data, patch_artist=True, widths=0.35, showfliers=True, medianprops={"linewidth": 2},
                        whiskerprops={"linewidth": 1}, capprops={"linewidth": 1},
                        flierprops={"marker": "o", "markersize": 3, "markeredgewidth": 0, "alpha": 0.5})
        for i, box in enumerate(bp["boxes"]):
            col = _class_color(i, n)
            box.set(facecolor=col, alpha=0.28, edgecolor=col, linewidth=1.2)
            bp["medians"][i].set_color(col)
            bp["whiskers"][2 * i].set_color(col)
            bp["whiskers"][2 * i + 1].set_color(col)
            bp["caps"][2 * i].set_color(col)
            bp["caps"][2 * i + 1].set_color(col)
            bp["fliers"][i].set(markerfacecolor=col)
        ax.set_xticklabels(names, color=INK)
        ax.grid(axis="x", visible=False)
        if n >= 2 and n <= config.EDA_MAX_CLASSES_COLORED:
            ax.legend([Line2D([0], [0], color=_class_color(i, n), lw=3) for i in range(n)], names, frameon=False,
                      fontsize=8.5, labelcolor=INK2, loc="best", title=state.target, title_fontsize=8.5)
        _title(ax, f"'{column}' for each class of '{state.target}'")
        _labels(ax, y=column)
        meds = [float(np.median(d)) for d in data]
        cap = "Median " + column + ": " + ", ".join(f"{nm} {_fmt(m)}" for nm, m in zip(names, meds)) + "."
        return {"file": _save(fig, out_dir, f"feature_vs_target_{_safe(column)}.png"),
                "title": f"{column} vs {state.target}", "caption": cap}

    # regression
    fig, ax = _new_fig()
    if low:
        groups = sorted(df["x"].unique())
        data = [df.loc[df["x"] == g, "y"].to_numpy() for g in groups]
        bp = ax.boxplot(data, patch_artist=True, widths=0.35, medianprops={"linewidth": 2, "color": SERIES[0]},
                        whiskerprops={"color": SERIES[0]}, capprops={"color": SERIES[0]},
                        flierprops={"marker": "o", "markersize": 3, "markeredgewidth": 0, "markerfacecolor": SERIES[0], "alpha": 0.5})
        for box in bp["boxes"]:
            box.set(facecolor=SERIES[0], alpha=0.28, edgecolor=SERIES[0], linewidth=1.2)
        ax.set_xticklabels([_val(g) for g in groups], color=INK)
        ax.grid(axis="x", visible=False)
        cap = f"Median {state.target} ranges from {_fmt(min(float(np.median(d)) for d in data))} to {_fmt(max(float(np.median(d)) for d in data))} across values of {column}."
    else:
        samp = df.sample(min(len(df), config.EDA_SCATTER_MAX_POINTS), random_state=0)
        ax.scatter(samp["x"], samp["y"], s=14, color=SERIES[0], alpha=0.35, linewidths=0)
        r = float(df["x"].corr(df["y"]))
        if np.isfinite(r) and df["x"].std() > 0:
            k, b = np.polyfit(df["x"], df["y"], 1)
            xs = np.array([df["x"].min(), df["x"].max()])
            ax.plot(xs, k * xs + b, color=INK, linewidth=2)
        cap = f"Straight-line correlation between {column} and {state.target}: r = {r:.2f}."
    _title(ax, f"'{state.target}' against '{column}'")
    _labels(ax, x=column, y=state.target)
    return {"file": _save(fig, out_dir, f"feature_vs_target_{_safe(column)}.png"),
            "title": f"{column} vs {state.target}", "caption": cap}


def correlation_heatmap(state, out_dir, facts=None, **_):
    feats = _numeric_features(state)
    if len(feats) < 2:
        raise ToolError("Need at least 2 numeric features for a correlation heatmap.")
    facts = facts or compute_eda_facts(state)
    cols = list(facts.get("_ranked", feats))[:config.EDA_HEATMAP_MAX_COLUMNS]
    if state.target and pd.api.types.is_numeric_dtype(state.df[state.target]):
        cols = cols + [state.target]
    corr = state.df[cols].corr()
    n = len(cols)
    side = min(9.5, max(5.2, 0.62 * n + 2.2))
    fig, ax = plt.subplots(figsize=(side, side * 0.88), dpi=config.EDA_DPI, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    shown = corr.to_numpy().copy()
    np.fill_diagonal(shown, np.nan)                 # a column always matches itself (r = 1): leave blank
    im = ax.imshow(np.ma.masked_invalid(shown), cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(cols, rotation=45, ha="right", color=INK2, fontsize=8.5)
    ax.set_yticklabels(cols, color=INK2, fontsize=8.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n, 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)          # 2px surface gap between cells
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    if n <= 10:
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                v = corr.iat[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if abs(v) > 0.65 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, labelsize=8.5, length=0)
    cb.set_label("correlation (-1 to +1)", color=INK2, fontsize=9)
    ax.set_title("Which columns move together (correlation)", loc="left", color=INK, fontsize=11.5, fontweight="bold", pad=12)
    fname = _save(fig, out_dir, "correlation_heatmap.png")
    off = corr.where(~np.eye(n, dtype=bool)).abs()
    i, j = np.unravel_index(np.nanargmax(off.to_numpy()), off.shape)
    cap = (f"Strongest pair: {cols[i]} and {cols[j]} (r = {corr.iat[i, j]:.2f}). Blue = move in opposite directions, red = move together."
           if n > 1 else "")
    return {"file": fname, "title": "Correlation heatmap", "caption": cap}


def feature_ranking(state, out_dir, facts=None, **_):
    kind, t, labels = _target_info(state)
    if kind is None:
        raise ToolError("No target column set, so features cannot be ranked.")
    facts = facts or compute_eda_facts(state)
    metric = facts["strength_metric"]
    rows = [(f["name"], f["mutual_info"] if metric == "mutual_info" else abs(f["corr_with_target"] or 0.0))
            for f in facts["top_features"]][:10]
    if not rows:
        raise ToolError("No numeric features to rank.")
    rows = [(n, v if v is not None else 0.0) for n, v in rows]
    h = max(2.8, 0.45 * len(rows) + 1.5)
    fig, ax = _new_fig(7.0, h)
    y = np.arange(len(rows))[::-1]
    vals = [v for _, v in rows]
    ax.barh(y, vals, height=0.5, color=SERIES[0])
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, _ in rows], color=INK)
    ax.grid(axis="y", visible=False)
    for yi, v in zip(y, vals):
        ax.text(v + max(vals) * 0.015, yi, f"{v:.3f}", va="center", color=INK, fontsize=9)
    ax.set_xlim(0, max(vals) * 1.18 if max(vals) > 0 else 1)
    what = "mutual information (any kind of relation)" if metric == "mutual_info" else "absolute correlation"
    _title(ax, f"Which features tell most about '{state.target}'")
    _labels(ax, x=f"Strength: {what}")
    cap = f"Strongest: {rows[0][0]} ({rows[0][1]:.3f})" + (f", then {rows[1][0]} ({rows[1][1]:.3f})." if len(rows) > 1 else ".") + \
          " Higher = knowing this feature helps predict the target more."
    return {"file": _save(fig, out_dir, "feature_ranking.png"), "title": "Feature ranking", "caption": cap}


# ------------------------------------------------------------------ REGISTRY + SAFE RUNNER
EDA_TOOLS = {
    "target_distribution": {"fn": target_distribution, "params": {},
                            "description": "Bar chart of the target's classes (or a histogram if numeric)."},
    "feature_ranking": {"fn": feature_ranking, "params": {},
                        "description": "Bar chart ranking the features by how much they tell about the target."},
    "correlation_heatmap": {"fn": correlation_heatmap, "params": {},
                            "description": "(takes NO parameters) Heatmap of correlations between the strongest features and the target."},
    "feature_distribution": {"fn": feature_distribution, "params": {"column": "numeric feature name"},
                             "description": "Histogram (or bar chart for 0/1 columns) of one feature."},
    "feature_vs_target": {"fn": feature_vs_target, "params": {"column": "numeric feature name"},
                          "description": "How one feature differs between target classes (boxplot / rate bars) or against a numeric target (scatter)."},
}


def eda_menu() -> str:
    return "\n".join(f"- {n}({', '.join(f'{k}: {v}' for k, v in t['params'].items())}): {t['description']}"
                     for n, t in EDA_TOOLS.items())


def run_eda_tool(state, out_dir, name, facts=None, drawn=None, **params) -> dict:
    """Run ONE chart tool safely. Refuses unknown tools, bad columns, repeats and too many charts."""
    drawn = drawn if drawn is not None else []
    if name not in EDA_TOOLS:
        return {"ok": False, "tool": name, "message": f"Unknown chart tool '{name}'. Available: {list(EDA_TOOLS)}"}
    key = (name, params.get("column"))
    if any(d["key"] == key for d in drawn):
        return {"ok": False, "tool": name, "message": "Refused: this chart was already drawn."}
    if len(drawn) >= config.EDA_MAX_CHARTS:
        return {"ok": False, "tool": name, "message": f"Refused: limit of {config.EDA_MAX_CHARTS} charts reached."}
    allowed = set(EDA_TOOLS[name]["params"])
    extra = set(params) - allowed
    if extra:
        return {"ok": False, "tool": name, "message": f"Refused: unexpected parameter(s) {sorted(extra)}."}
    try:
        res = EDA_TOOLS[name]["fn"](state, out_dir, facts=facts, **params)
    except ToolError as e:
        return {"ok": False, "tool": name, "message": f"Refused: {e}"}
    except Exception as e:                      # a drawing bug must never crash the agent
        plt.close("all")
        return {"ok": False, "tool": name, "message": f"Chart failed: {type(e).__name__}: {e}"}
    drawn.append({"key": key, **res})
    return {"ok": True, "tool": name, "message": f"Saved {res['file']}", **res}
