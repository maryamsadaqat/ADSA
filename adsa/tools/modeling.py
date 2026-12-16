"""Modelling tools (Step 5): split, candidate models, cross-validation, tuning, final exam, charts.

Safety design (why results can be trusted):
  * The split happens FIRST. The test part is locked away and never used to choose anything.
  * Everything that learns from data (imputer, scaler, SMOTE, the model) lives INSIDE a pipeline, so during
    cross-validation each fold learns only from its own training part. SMOTE never sees validation or test rows.
  * Models are chosen by cross-validation on the training part only. The test part is used once, at the end.
  * Any model that crashes is dropped with a reason; it never stops the run.
"""
import math
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, make_scorer, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from adsa import config
from adsa.ingestion import DatasetState
from adsa.tools import eda as viz
from adsa.tools.cleaning import ToolError
from adsa.tools.inspection import detect_target_type

try:                                    # SMOTE is optional: without it the agent simply uses the other strategies
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAVE_SMOTE = True
except Exception:                       # not installed, or not compatible with this scikit-learn
    SMOTE = ImbPipeline = None
    HAVE_SMOTE = False

MODEL_NAMES = ["linear_model", "random_forest", "gradient_boosting"]      # simple -> complex (also the tie-break order)
STRATEGIES = ["none", "class_weight", "smote"]
DISPLAY = {"linear_model": {"classification": "Logistic regression", "regression": "Ridge regression"},
           "random_forest": {"classification": "Random forest", "regression": "Random forest"},
           "gradient_boosting": {"classification": "Gradient boosting", "regression": "Gradient boosting"},
           "dummy": {"classification": "Baseline (always the common answer)", "regression": "Baseline (always the average)"}}
STRATEGY_TEXT = {"none": "", "class_weight": " + class weights", "smote": " + SMOTE"}


def model_menu() -> str:
    return ("MODELS: linear_model (logistic/ridge regression, fast, simple), random_forest (many decision trees, robust), "
            "gradient_boosting (trees that correct each other, often strongest)\n"
            "IMBALANCE STRATEGIES (only used when the target is imbalanced): none, class_weight (rarer class counts more), "
            "smote (create synthetic rare-class rows, inside training folds only)")


def variant_name(model: str, strategy: str, problem: str) -> str:
    return DISPLAY[model][problem] + STRATEGY_TEXT.get(strategy, "")


# ------------------------------------------------------------------ DATA PREPARATION + SPLIT
def prepare_data(state: DatasetState) -> dict:
    """Pick features, encode y, split into train / test. Refuses clearly when modelling would be meaningless."""
    if not state.target or state.target not in state.df.columns:
        raise ToolError("No target column set: nothing to predict.")
    df = state.df.copy()
    n_before = len(df)
    df = df[df[state.target].notna()]
    t = df[state.target]
    if not pd.api.types.is_numeric_dtype(t):
        raise ToolError(f"Target '{state.target}' is still text. Run the cleaning step first (it encodes the target).")
    if len(df) < config.MODEL_MIN_ROWS:
        raise ToolError(f"Only {len(df)} usable rows; at least {config.MODEL_MIN_ROWS} are needed for a meaningful model.")

    skipped, feats = [], []
    for c in df.columns:
        if c == state.target:
            continue
        s = df[c]
        if pd.api.types.is_bool_dtype(s):
            df[c] = s.astype(int)
            feats.append(c)
        elif pd.api.types.is_numeric_dtype(s):
            feats.append(c)
        else:
            skipped.append(c)
    if not feats:
        raise ToolError("No numeric feature columns left to learn from.")
    X = df[feats].replace([np.inf, -np.inf], np.nan).astype(float)
    constant = [c for c in feats if X[c].nunique(dropna=True) <= 1]
    if len(constant) == len(feats):
        raise ToolError("Every feature is constant; nothing to learn from.")

    problem = detect_target_type(t)
    inv = {v: k for k, v in (state.target_mapping or {}).items()}
    warnings_ = []
    if problem == "classification":
        classes = sorted(t.unique())
        if len(classes) < 2:
            raise ToolError("The target has only one class; there is nothing to predict.")
        counts = t.value_counts()
        too_small = [str(inv.get(k, k)) for k, v in counts.items() if v < config.MODEL_MIN_CLASS_ROWS]
        if too_small:
            raise ToolError(f"Class(es) {too_small} have fewer than {config.MODEL_MIN_CLASS_ROWS} rows; "
                            "a model cannot learn or be tested on so few examples.")
        if len(classes) == 2:
            pos = 1 if 1 in classes else classes[-1]
            other = [c for c in classes if c != pos][0]
            y = (t == pos).astype(int)
            labels = {0: str(inv.get(other, other)), 1: str(inv.get(pos, pos))}
        else:
            code = {c: i for i, c in enumerate(classes)}
            y = t.map(code).astype(int)
            labels = {code[c]: str(inv.get(c, c)) for c in classes}
        strat = y
    else:
        y = t.astype(float)
        labels = {}
        strat = None

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=config.MODEL_TEST_SIZE,
                                              random_state=config.MODEL_SEED, stratify=strat)
    data = {"problem": problem, "features": feats, "skipped_columns": skipped, "constant_features": constant,
            "X_train": X_tr, "X_test": X_te, "y_train": y_tr, "y_test": y_te, "labels": labels,
            "n_rows": int(len(df)), "n_dropped_missing_target": int(n_before - len(df)), "warnings": warnings_}
    if problem == "classification":
        tc = y_tr.value_counts()
        data["n_classes"] = len(labels)
        data["train_counts"] = {int(k): int(v) for k, v in tc.sort_index().items()}
        data["min_train_class"] = int(tc.min())
        data["imbalance_ratio"] = round(float(tc.max() / tc.min()), 2)
        data["is_imbalanced"] = data["imbalance_ratio"] > config.IMBALANCE_RATIO
        data["cv_folds"] = int(max(2, min(config.MODEL_CV_FOLDS, tc.min())))
    else:
        data["n_classes"] = 0
        data["cv_folds"] = config.MODEL_CV_FOLDS
        data["imbalance_ratio"], data["is_imbalanced"] = 1.0, False
    data["primary_metric"] = "r2" if problem == "regression" else ("f1" if data["n_classes"] == 2 else "f1_macro")
    data["primary_text"] = {"r2": "R-squared", "f1": f"F1 of '{labels.get(1, '1')}'" if labels else "F1",
                            "f1_macro": "macro F1"}[data["primary_metric"]]

    # suspiciously perfect single features (possible leakage)
    try:
        yy = data["y_train"].astype(float)
        if problem == "regression" or data["n_classes"] == 2:
            for c in feats:
                r = X_tr[c].fillna(X_tr[c].median()).corr(yy)
                if np.isfinite(r) and abs(r) >= config.MODEL_LEAKAGE_CORR:
                    warnings_.append(f"Feature '{c}' is almost perfectly correlated with the target (|r| = {abs(r):.2f}). "
                                     "It may contain the answer itself (data leakage); check where it comes from.")
    except Exception:
        pass
    if len(y_te) < 30:
        warnings_.append(f"The final-exam set has only {len(y_te)} rows, so its score is a rough estimate.")
    if problem == "classification" and (y_te.value_counts().min() < 5):
        warnings_.append(f"The final-exam set contains only {int(y_te.value_counts().min())} row(s) of the rarest class; "
                         "its precision/recall are very uncertain.")
    return data


# ------------------------------------------------------------------ CANDIDATES
def smote_k(data: dict):
    """Neighbours SMOTE may use inside a training fold; None if the rare class is too small."""
    m, folds = data.get("min_train_class", 0), data["cv_folds"]
    k = min(5, m - math.ceil(m / folds) - 1)
    return k if k >= 1 else None


def allowed_strategies(model: str, data: dict) -> list:
    out = ["none"]
    if data["problem"] == "classification" and data["is_imbalanced"]:
        out.append("class_weight")
        if HAVE_SMOTE and smote_k(data) is not None:
            out.append("smote")
    return out


def make_estimator(model: str, strategy: str, data: dict):
    """Build ONE pipeline: impute -> (scale) -> (SMOTE) -> model. All steps learn from training rows only."""
    problem, seed = data["problem"], config.MODEL_SEED
    if strategy not in STRATEGIES:
        raise ToolError(f"Unknown strategy '{strategy}'.")
    if strategy != "none" and problem != "classification":
        raise ToolError(f"Strategy '{strategy}' only applies to classification.")
    if strategy == "smote" and (not HAVE_SMOTE or smote_k(data) is None):
        raise ToolError("SMOTE is not available (package missing, or the rare class is too small).")
    cw = "balanced" if strategy == "class_weight" else None
    clf = problem == "classification"
    try:
        if model == "dummy":
            est = DummyClassifier(strategy="most_frequent") if clf else DummyRegressor(strategy="mean")
        elif model == "linear_model":
            est = LogisticRegression(max_iter=2000, class_weight=cw, random_state=seed) if clf else Ridge(alpha=1.0)
        elif model == "random_forest":
            est = (RandomForestClassifier(n_estimators=200, class_weight=cw, random_state=seed, n_jobs=1) if clf
                   else RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=1))
        elif model == "gradient_boosting":
            est = (HistGradientBoostingClassifier(class_weight=cw, random_state=seed) if clf
                   else HistGradientBoostingRegressor(random_state=seed))
        else:
            raise ToolError(f"Unknown model '{model}'. Available: {MODEL_NAMES}")
    except TypeError as e:
        raise ToolError(f"Model '{model}' does not support strategy '{strategy}' in this scikit-learn version ({e}).")
    steps = [("impute", SimpleImputer(strategy="median"))]
    if model == "linear_model" or strategy == "smote":
        steps.append(("scale", StandardScaler()))
    if strategy == "smote":
        steps.append(("smote", SMOTE(k_neighbors=smote_k(data), random_state=seed)))
        steps.append(("model", est))
        return ImbPipeline(steps)
    steps.append(("model", est))
    return Pipeline(steps)


# ------------------------------------------------------------------ SCORING
def _scorers(data: dict) -> dict:
    if data["problem"] == "regression":
        return {"primary": "r2", "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"}
    if data["n_classes"] == 2:
        return {"primary": make_scorer(f1_score, pos_label=1, zero_division=0), "accuracy": "accuracy",
                "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
                "recall": make_scorer(recall_score, pos_label=1, zero_division=0), "roc_auc": "roc_auc"}
    return {"primary": make_scorer(f1_score, average="macro", zero_division=0), "accuracy": "accuracy",
            "precision": make_scorer(precision_score, average="macro", zero_division=0),
            "recall": make_scorer(recall_score, average="macro", zero_division=0)}


def _cv(data):
    cls = StratifiedKFold if data["problem"] == "classification" else KFold
    return cls(n_splits=data["cv_folds"], shuffle=True, random_state=config.MODEL_SEED)


def cv_data(data: dict):
    """Training rows used for cross-validation (a sample if the training set is huge)."""
    X, y = data["X_train"], data["y_train"]
    if len(X) <= config.MODEL_CV_MAX_ROWS:
        return X, y, False
    Xs, _, ys, _ = train_test_split(X, y, train_size=config.MODEL_CV_MAX_ROWS, random_state=config.MODEL_SEED,
                                    stratify=y if data["problem"] == "classification" else None)
    return Xs, ys, True


def cross_validate_model(model: str, strategy: str, data: dict) -> dict:
    """Cross-validate one candidate on the TRAINING part. Raises ToolError with the reason if it cannot run."""
    est = make_estimator(model, strategy, data)
    X, y, _ = cv_data(data)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = cross_validate(est, X, y, cv=_cv(data), scoring=_scorers(data), return_train_score=False,
                                 error_score="raise", n_jobs=1)
    except Exception as e:
        raise ToolError(f"{variant_name(model, strategy, data['problem'])} failed: {type(e).__name__}: {str(e)[:150]}")
    sign = {"mae": -1, "rmse": -1}
    metrics = {k[5:]: float(np.mean(v)) * sign.get(k[5:], 1) for k, v in res.items() if k.startswith("test_")}
    std = float(np.std(res["test_primary"]))
    return {"model": model, "strategy": strategy, "name": variant_name(model, strategy, data["problem"]),
            "cv_primary": metrics["primary"], "cv_std": std, "cv_metrics": metrics}


def primary_score(est, X, y, data: dict) -> float:
    """The main score of a fitted model on the given rows (used on TRAINING rows to detect memorising)."""
    pred = est.predict(X)
    if data["problem"] == "regression":
        return float(r2_score(y, pred))
    if data["n_classes"] == 2:
        return float(f1_score(y, pred, pos_label=1, zero_division=0))
    return float(f1_score(y, pred, average="macro", zero_division=0))


REGULARIZED = {      # cautious settings: shallower trees, bigger leaves, stronger penalty (used only when the model memorises)
    "random_forest": {"model__max_depth": [3, 4, 5, 6], "model__min_samples_leaf": [5, 10, 20], "model__max_features": ["sqrt", 0.5]},
    "gradient_boosting": {"model__learning_rate": [0.03, 0.05, 0.1], "model__max_depth": [2, 3], "model__max_leaf_nodes": [7, 15],
                          "model__min_samples_leaf": [20, 40], "model__l2_regularization": [1.0, 5.0]},
}


def tune(model: str, strategy: str, data: dict, grid: dict = None) -> dict:
    """Small random search on the winning model, using only the training part. Returns best params + score."""
    grids = {
        "linear_model": {"model__C": [0.01, 0.1, 1, 10, 100]} if data["problem"] == "classification"
        else {"model__alpha": [0.01, 0.1, 1, 10, 100]},
        "random_forest": {"model__max_depth": [None, 4, 8, 12], "model__min_samples_leaf": [1, 2, 5, 10],
                          "model__max_features": ["sqrt", 0.5, 1.0]},
        "gradient_boosting": {"model__learning_rate": [0.03, 0.05, 0.1, 0.2], "model__max_depth": [None, 3, 5],
                              "model__max_leaf_nodes": [15, 31], "model__l2_regularization": [0.0, 0.1, 1.0]},
    }
    est = make_estimator(model, strategy, data)
    X, y, _ = cv_data(data)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search = RandomizedSearchCV(est, grid or grids[model], n_iter=config.MODEL_TUNE_ITER if len(X) <= 5000 else 4, scoring=_scorers(data)["primary"],
                                        cv=_cv(data), random_state=config.MODEL_SEED, n_jobs=1, refit=False, error_score="raise")
            search.fit(X, y)
    except Exception as e:
        raise ToolError(f"tuning failed: {type(e).__name__}: {str(e)[:150]}")
    return {"params": {k: (None if v is None else (v.item() if hasattr(v, "item") else v)) for k, v in search.best_params_.items()},
            "cv_primary": float(search.best_score_)}


def fit_final(model: str, strategy: str, data: dict, params: dict = None):
    est = make_estimator(model, strategy, data)
    if params:
        est.set_params(**params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.fit(data["X_train"], data["y_train"])
    return est


def test_metrics(est, data: dict) -> dict:
    """The final exam: score the fitted model on rows it has never seen."""
    X, y = data["X_test"], data["y_test"]
    pred = est.predict(X)
    if data["problem"] == "regression":
        return {"primary": float(r2_score(y, pred)), "r2": float(r2_score(y, pred)), "mae": float(mean_absolute_error(y, pred)),
                "rmse": float(math.sqrt(mean_squared_error(y, pred))), "_pred": pred}
    out = {"accuracy": float(accuracy_score(y, pred))}
    if data["n_classes"] == 2:
        out.update({"primary": float(f1_score(y, pred, pos_label=1, zero_division=0)),
                    "precision": float(precision_score(y, pred, pos_label=1, zero_division=0)),
                    "recall": float(recall_score(y, pred, pos_label=1, zero_division=0)), "roc_auc": None})
        try:
            out["roc_auc"] = float(roc_auc_score(y, est.predict_proba(X)[:, 1]))
        except Exception:
            pass
    else:
        out.update({"primary": float(f1_score(y, pred, average="macro", zero_division=0)),
                    "precision": float(precision_score(y, pred, average="macro", zero_division=0)),
                    "recall": float(recall_score(y, pred, average="macro", zero_division=0))})
    out["confusion"] = confusion_matrix(y, pred, labels=sorted(data["labels"])).tolist()
    out["_pred"] = pred
    return out


# ------------------------------------------------------------------ CHARTS
MUTED = "#c3c2bd"
BLUE_RAMP = viz.LinearSegmentedColormap.from_list("blue_seq", ["#cde2fb", "#3987e5", "#104281"])


def chart_comparison(rows: list, winner: str, data: dict, out_dir, naive: dict = None) -> str:
    """Bars: cross-validation score of the best version of each model. Winner highlighted, others muted."""
    plt = viz.plt
    rows = sorted(rows, key=lambda r: r["cv_primary"])
    h = max(2.8, 0.55 * len(rows) + 1.6)
    fig, ax = viz._new_fig(7.4, h)
    y = np.arange(len(rows))
    lo = min(0.0, min(r["cv_primary"] for r in rows))
    ax.barh(y, [r["cv_primary"] for r in rows], height=0.5,
            color=[viz.SERIES[0] if r["name"] == winner else MUTED for r in rows])
    ax.errorbar([r["cv_primary"] for r in rows], y, xerr=[r["cv_std"] for r in rows], fmt="none", ecolor=viz.INK2, elinewidth=1, capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels([r["name"] for r in rows], color=viz.INK, fontsize=9)
    ax.grid(axis="y", visible=False)
    top = max(r["cv_primary"] + r["cv_std"] for r in rows)
    span = max(top - lo, 0.1)
    for yi, r in zip(y, rows):
        ax.text(max(r["cv_primary"] + r["cv_std"], 0) + span * 0.02, yi, f"{r['cv_primary']:.3f}", va="center", color=viz.INK, fontsize=9)
    ax.set_xlim(lo - span * 0.05 if lo < 0 else 0, max(top, naive["value"] if naive else 0) + span * 0.18)
    if naive and naive["value"] > 0.001:
        ax.axvline(naive["value"], color=viz.INK3, linewidth=1)         # thin solid line: the no-skill level
    handles = [viz.Line2D([0], [0], color=viz.SERIES[0], lw=6), viz.Line2D([0], [0], color=MUTED, lw=6)]
    names = ["Chosen model", "Other models"]
    if naive and naive["value"] > 0.001:
        handles.append(viz.Line2D([0], [0], color=viz.INK3, lw=1.5))
        names.append("Naive guess")
    ax.legend(handles, names, frameon=False, fontsize=8.5, labelcolor=viz.INK2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(handles))
    viz._title(ax, "Model comparison (cross-validation on training data)")
    viz._labels(ax, x=f"{data['primary_text']}  (bar = average over {data['cv_folds']} folds, whisker = spread)")
    return viz._save(fig, out_dir, "model_comparison.png")


def chart_confusion(cm: list, data: dict, title: str, out_dir) -> str:
    labels = [data["labels"][k] for k in sorted(data["labels"])]
    arr = np.array(cm)
    n = len(labels)
    side = min(8.0, max(4.6, 0.9 * n + 2.6))
    fig, ax = viz.plt.subplots(figsize=(side, side * 0.9), dpi=config.EDA_DPI, facecolor=viz.SURFACE)
    ax.set_facecolor(viz.SURFACE)
    ax.imshow(arr, cmap=BLUE_RAMP, vmin=0, vmax=max(arr.max(), 1))
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, color=viz.INK2, fontsize=9, rotation=30 if n > 4 else 0, ha="right" if n > 4 else "center")
    ax.set_yticklabels(labels, color=viz.INK2, fontsize=9)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n, 1), minor=True)
    ax.grid(which="minor", color=viz.SURFACE, linewidth=3)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    rowsum = arr.sum(axis=1, keepdims=True)
    for i in range(n):
        for j in range(n):
            pct = 100 * arr[i, j] / rowsum[i, 0] if rowsum[i, 0] else 0
            ax.text(j, i, f"{arr[i, j]}\n({pct:.0f}%)", ha="center", va="center", fontsize=9.5,
                    color="#ffffff" if arr[i, j] > arr.max() * 0.3 else viz.INK)
    ax.set_xlabel("Predicted", color=viz.INK2, fontsize=9.5)
    ax.set_ylabel("Actual", color=viz.INK2, fontsize=9.5)
    ax.set_title(title, loc="left", color=viz.INK, fontsize=11.5, fontweight="bold", pad=12)
    return viz._save(fig, out_dir, "confusion_matrix.png")


def chart_pred_vs_actual(y_true, y_pred, title: str, out_dir) -> str:
    fig, ax = viz._new_fig(6.2, 4.8)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) > config.EDA_SCATTER_MAX_POINTS:
        idx = np.random.default_rng(0).choice(len(y_true), config.EDA_SCATTER_MAX_POINTS, replace=False)
        y_true, y_pred = y_true[idx], y_pred[idx]
    ax.scatter(y_true, y_pred, s=16, color=viz.SERIES[0], alpha=0.4, linewidths=0)
    lo, hi = float(min(y_true.min(), y_pred.min())), float(max(y_true.max(), y_pred.max()))
    ax.plot([lo, hi], [lo, hi], color=viz.INK, linewidth=1.5)
    ax.text(hi, lo, "perfect prediction line ", ha="right", va="bottom", color=viz.INK2, fontsize=8.5)
    viz._title(ax, title)
    viz._labels(ax, x="Actual value", y="Predicted value")
    return viz._save(fig, out_dir, "predicted_vs_actual.png")
