"""Explainability tools (Step 6): WHICH features drive the chosen model, in WHICH direction, and for WHICH cases.

Two independent methods are used so one can check the other:
  * SHAP values       - how much each feature pushed each individual prediction up or down (direction + size).
  * Permutation score - how much the final-exam score DROPS when one feature is shuffled (needs no extra package).

SHAP explains what the MODEL uses. It does not prove what causes the outcome in the real world.
If SHAP is missing or fails, the run falls back to permutation importance only and says so.
"""
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from adsa import config
from adsa.tools import eda as viz
from adsa.tools import modeling as M
from adsa.tools.cleaning import ToolError

try:
    import shap
    HAVE_SHAP = True
except Exception:                  # not installed or incompatible: the agent falls back to permutation importance
    shap = None
    HAVE_SHAP = False

RED, BLUE = viz.SERIES[7], viz.SERIES[0]          # diverging poles: raises / lowers the prediction
SEQ = viz.LinearSegmentedColormap.from_list("blue_seq2", ["#cde2fb", "#3987e5", "#104281"])


# ------------------------------------------------------------------ loading + transformation
def load_bundle(path) -> dict:
    try:
        b = joblib.load(path)
    except Exception as e:
        raise ToolError(f"Could not load the saved model '{path}': {type(e).__name__}: {str(e)[:120]}")
    need = {"model", "features", "problem", "labels", "X_train", "X_test", "y_test"}
    if not isinstance(b, dict) or not need <= set(b):
        raise ToolError("The model file is not in the expected format (run the modelling step again).")
    return b


def data_view(bundle: dict) -> dict:
    """Minimal 'data' dict that the scoring helpers of modeling.py understand."""
    labels = bundle["labels"] or {}
    return {"problem": bundle["problem"], "n_classes": len(labels) if bundle["problem"] == "classification" else 0, "labels": labels}


def transform_through(est, X: pd.DataFrame) -> pd.DataFrame:
    """Apply every step of the pipeline except the model (and except SMOTE, which only exists for training)."""
    Xt = X
    for name, step in est.steps[:-1]:
        if name == "smote":
            continue
        out = step.transform(Xt)
        if out.shape[1] != X.shape[1]:
            raise ToolError("A preprocessing step changed the number of columns; cannot map explanations to features.")
        Xt = pd.DataFrame(out, columns=X.columns, index=X.index)
    return Xt


# ------------------------------------------------------------------ SHAP
def _explain_rows(n_features: int, n_available: int) -> int:
    per_row = (2 * n_features + 1) * config.EXPLAIN_BACKGROUND
    cap = max(30, int(config.EXPLAIN_EVAL_BUDGET / max(per_row, 1)))
    return int(min(config.EXPLAIN_MAX_ROWS, cap, n_available))


def _normalize(sv, problem: str, n_classes: int, n_rows: int, n_feats: int) -> np.ndarray:
    """Different SHAP versions return different shapes. Return (rows, features) or (rows, features, classes)."""
    if hasattr(sv, "values"):
        sv = sv.values
    if isinstance(sv, list):
        sv = np.stack(sv, axis=-1)
    sv = np.asarray(sv, dtype=float)
    if sv.ndim == 3 and problem == "classification" and n_classes == 2:
        sv = sv[:, :, 1]
    if sv.ndim == 3 and sv.shape[2] == 1:
        sv = sv[:, :, 0]
    if sv.shape[0] != n_rows or sv.shape[1] != n_feats:
        raise ToolError(f"Unexpected SHAP output shape {sv.shape}.")
    return sv


def compute_shap(bundle: dict) -> dict:
    """SHAP values for a sample of the test rows. Raises ToolError when SHAP cannot be used."""
    if not HAVE_SHAP:
        raise ToolError("The package 'shap' is not installed (pip install shap).")
    est, feats = bundle["model"], bundle["features"]
    problem, nc = bundle["problem"], data_view(bundle)["n_classes"]
    X_te, X_tr = bundle["X_test"][feats], bundle["X_train"][feats]
    n = _explain_rows(len(feats), len(X_te))
    rows = X_te.sample(n, random_state=config.MODEL_SEED) if n < len(X_te) else X_te
    bg_raw = X_tr.sample(min(config.EXPLAIN_BACKGROUND, len(X_tr)), random_state=config.MODEL_SEED)
    Xt_rows, Xt_bg = transform_through(est, rows), transform_through(est, bg_raw)
    model = est.steps[-1][1]
    method, sv = None, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if type(model).__name__ in ("RandomForestClassifier", "RandomForestRegressor"):
            try:
                sv = shap.TreeExplainer(model).shap_values(Xt_rows, check_additivity=False)
                sv = _normalize(sv, problem, nc, len(Xt_rows), len(feats))
                method = "SHAP TreeExplainer"
            except Exception:
                sv = None
        if sv is None:
            def f(A):
                df = pd.DataFrame(A, columns=feats)
                if problem == "regression":
                    return model.predict(df)
                p = model.predict_proba(df)
                return p[:, 1] if nc == 2 else p
            try:
                ex = shap.Explainer(f, Xt_bg.to_numpy(), algorithm="permutation", silent=True)
                res = ex(Xt_rows.to_numpy(), max_evals=2 * len(feats) + 1, silent=True)
                sv = _normalize(res, problem, nc, len(Xt_rows), len(feats))
                method = "SHAP PermutationExplainer"
            except ToolError:
                raise
            except Exception as e:
                raise ToolError(f"SHAP failed: {type(e).__name__}: {str(e)[:150]}")
    if not np.isfinite(sv).all():
        raise ToolError("SHAP returned non-finite values.")
    return {"values": sv, "rows": rows, "method": method, "n_explained": len(rows)}


# ------------------------------------------------------------------ permutation cross-check
def permutation_scores(bundle: dict) -> pd.Series:
    """Score drop on the TEST rows when one feature is shuffled (model-agnostic, uses the full pipeline)."""
    feats = bundle["features"]
    scorer = M._scorers(data_view(bundle))["primary"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = permutation_importance(bundle["model"], bundle["X_test"][feats], bundle["y_test"], scoring=scorer,
                                   n_repeats=5, random_state=config.MODEL_SEED, n_jobs=1)
    return pd.Series(np.clip(r.importances_mean, 0, None), index=feats).sort_values(ascending=False)


# ------------------------------------------------------------------ summaries
def impact_text(v: float, problem: str, target: str = "") -> str:
    """Size of an impact in words a beginner understands."""
    if problem == "classification":
        return f"{100 * abs(v):.1f} percentage points"
    return f"{abs(v):,.2f}" if abs(v) < 100 else f"{abs(v):,.0f}"


def feature_summary(sv: np.ndarray, rows: pd.DataFrame, feats: list, problem: str, n_classes: int) -> list:
    """Per feature: size of impact, share of the total, and direction (single-value outcomes only)."""
    multi = sv.ndim == 3
    absmean = np.abs(sv).mean(axis=0)
    absmean = absmean.mean(axis=1) if multi else absmean
    total = float(absmean.sum()) or 1.0
    out = []
    for i, f in enumerate(feats):
        d = {"name": f, "mean_abs_impact": float(absmean[i]), "share_pct": round(100 * float(absmean[i]) / total, 1),
             "direction": None, "detail": {}}
        if not multi:
            x, s = rows[f].reset_index(drop=True), pd.Series(sv[:, i])
            uniq = sorted(x.dropna().unique())
            if len(uniq) == 2:
                lo, hi = uniq
                m_lo, m_hi = float(s[x == lo].mean()), float(s[x == hi].mean())
                d["detail"] = {"low_value": float(lo), "high_value": float(hi), "impact_low": m_lo, "impact_high": m_hi}
                diff = m_hi - m_lo
                d["direction"] = "up" if diff > 0 else "down"
                d["effect"] = float(diff)
            elif len(uniq) > 2:
                corr = x.corr(s, method="spearman")
                q_lo, q_hi = x.quantile(0.25), x.quantile(0.75)
                lo_m = float(s[x <= q_lo].mean())
                hi_m = float(s[x >= q_hi].mean())
                d["detail"] = {"spearman": None if pd.isna(corr) else round(float(corr), 3), "impact_lowest_quarter": lo_m, "impact_highest_quarter": hi_m}
                if not pd.isna(corr) and abs(corr) >= config.EXPLAIN_DIRECTION_CORR:
                    d["direction"] = "up" if corr > 0 else "down"
                else:
                    d["direction"] = "mixed"
        out.append(d)
    return sorted(out, key=lambda d: -d["mean_abs_impact"])


def local_cases(sv: np.ndarray, rows: pd.DataFrame, bundle: dict, base: float) -> list:
    """Two example predictions explained in detail: the highest prediction, and the most wrong one."""
    if sv.ndim == 3:
        return []
    est, feats, problem = bundle["model"], bundle["features"], bundle["problem"]
    y = bundle["y_test"].loc[rows.index].to_numpy(dtype=float)
    pred = est.predict_proba(rows[feats])[:, 1] if (problem == "classification" and data_view(bundle)["n_classes"] == 2) else est.predict(rows[feats])
    pred = np.asarray(pred, dtype=float)
    picks = [("highest prediction", int(np.argmax(pred)))]
    err = np.abs(y - pred)
    worst = int(np.argmax(err))
    if worst != picks[0][1] and err[worst] > 0:
        picks.append(("biggest miss", worst))
    out = []
    for label, i in picks:
        order = np.argsort(-np.abs(sv[i]))[:8]
        out.append({"label": label, "predicted": float(pred[i]), "actual": float(y[i]), "base": float(base),
                    "contributions": [{"feature": feats[j], "value": float(rows.iloc[i][feats[j]]), "impact": float(sv[i, j])} for j in order]})
    return out


# ------------------------------------------------------------------ charts
def _unit_label(bundle: dict) -> str:
    pos = (bundle["labels"] or {}).get(1, "1")
    if bundle["problem"] == "regression":
        return f"predicted {bundle['target']} (same units as the target)"
    if len(bundle["labels"] or {}) == 2:
        return f"probability of '{pos}' (0.10 = 10 points)"
    return "predicted probability (averaged over classes)"


def chart_importance(rows: list, method: str, bundle: dict, out_dir) -> str:
    rows = rows[:config.EXPLAIN_TOP_FEATURES]
    h = max(2.8, 0.45 * len(rows) + 1.6)
    fig, ax = viz._new_fig(7.4, h)
    y = np.arange(len(rows))[::-1]
    vals = [r["value"] for r in rows]
    ax.barh(y, vals, height=0.5, color=viz.SERIES[0])
    ax.set_yticks(y)
    ax.set_yticklabels([r["name"] for r in rows], color=viz.INK)
    ax.grid(axis="y", visible=False)
    for yi, r in zip(y, rows):
        ax.text(r["value"] + max(vals) * 0.015, yi, r["label"], va="center", color=viz.INK, fontsize=9)
    ax.set_xlim(0, max(vals) * 1.3 if max(vals) > 0 else 1)
    viz._title(ax, "Which features the model relies on most")
    if method.startswith("SHAP"):
        viz._labels(ax, x=f"Average impact on {_unit_label(bundle)}")
    else:
        viz._labels(ax, x="Drop in the final-exam score when this feature is shuffled")
    return viz._save(fig, out_dir, "feature_importance.png")


def chart_beeswarm(sv: np.ndarray, rows: pd.DataFrame, summary: list, bundle: dict, out_dir) -> str:
    top = [d["name"] for d in summary[:config.EXPLAIN_BEESWARM]]
    feats = bundle["features"]
    h = max(3.2, 0.55 * len(top) + 1.8)
    fig, ax = viz._new_fig(7.6, h)
    rng = np.random.default_rng(0)
    for k, name in enumerate(top):
        j = feats.index(name)
        x = rows[name].reset_index(drop=True)
        pct = x.rank(method="average", pct=True).to_numpy()
        ypos = len(top) - 1 - k + rng.uniform(-0.28, 0.28, len(x))
        ax.scatter(sv[:, j], ypos, c=pct, cmap=SEQ, vmin=0, vmax=1, s=14, alpha=0.85, linewidths=0)
    ax.axvline(0, color=viz.INK3, linewidth=1)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top[::-1], color=viz.INK)
    ax.grid(axis="y", visible=False)
    sm = viz.plt.cm.ScalarMappable(cmap=SEQ, norm=viz.plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, ticks=[0, 1], fraction=0.04, pad=0.02)
    cb.ax.set_yticklabels(["low", "high"], color=viz.INK2, fontsize=8.5)
    cb.set_label("feature value", color=viz.INK2, fontsize=9)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    viz._title(ax, "How each feature pushes the prediction (each dot = one row)")
    viz._labels(ax, x=f"Impact on {_unit_label(bundle)}  (right = up, left = down)")
    return viz._save(fig, out_dir, "shap_direction.png")


def chart_local(case: dict, idx: int, bundle: dict, out_dir) -> str:
    items = case["contributions"][::-1]
    fig, ax = viz._new_fig(7.6, max(3.0, 0.5 * len(items) + 1.9))
    y = np.arange(len(items))
    vals = [c["impact"] for c in items]
    ax.barh(y, vals, height=0.5, color=[RED if v > 0 else BLUE for v in vals])
    ax.axvline(0, color=viz.INK3, linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c['feature']} = {c['value']:.4g}" for c in items], color=viz.INK, fontsize=9)
    ax.grid(axis="y", visible=False)
    span = max(abs(v) for v in vals) or 1
    for yi, v in zip(y, vals):
        ax.text(v + (span * 0.02 if v >= 0 else -span * 0.02), yi, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", color=viz.INK, fontsize=8.5)
    ax.set_xlim(-span * 1.3, span * 1.3)
    ax.legend([viz.Line2D([0], [0], color=RED, lw=6), viz.Line2D([0], [0], color=BLUE, lw=6)], ["raises the prediction", "lowers the prediction"],
              frameon=False, fontsize=8.5, labelcolor=viz.INK2, loc="lower right")
    is_prob = bundle["problem"] == "classification"
    fmt = (lambda v: f"{100 * v:.0f}%") if is_prob else (lambda v: f"{v:,.2f}")
    viz._title(ax, f"One case ({case['label']})\npredicted {fmt(case['predicted'])}, average prediction {fmt(case['base'])}, actual {case['actual']:.4g}")
    viz._labels(ax, x=f"Impact on {_unit_label(bundle)}")
    return viz._save(fig, out_dir, f"explain_case_{idx}.png")
