"""Regression tests for the Titanic round of improvements, on a synthetic Titanic-like file (no download needed).
Run:  python tests/test_titanic_like.py
"""
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from adsa import config
from adsa.eda_agent import ensure_top_charts, strongest_distinct
from adsa.explain_agent import _facts
from adsa.ingestion import load_dataset
from adsa.pipeline import run_pipeline
from adsa.planner import clean_dataset

TMP = Path(tempfile.mkdtemp())
results = []
T0 = time.time()


def check(name, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"   {detail}" if (detail and not cond) else ""))


def titanic_like(n=891, seed=3):
    rng = np.random.default_rng(seed)
    pclass = rng.choice([1, 2, 3], n, p=[.24, .21, .55])
    sex = rng.choice(["male", "female"], n, p=[.65, .35])
    age = np.clip(rng.normal(30, 14, n), 0.4, 80).round(1)
    fare = np.round(rng.lognormal(np.where(pclass == 1, 4.3, np.where(pclass == 2, 3.0, 2.2)), 0.6), 2)
    fare[:5] = [512.33, 512.33, 263.0, 247.5, 211.3]
    z = 1.2 - 2.4 * (sex == "male") - 0.9 * (pclass - 2) - 0.02 * (age - 30) + rng.normal(0, 0.9, n)
    df = pd.DataFrame({"PassengerId": range(1, n + 1), "Survived": (z > 0).astype(int), "Pclass": pclass,
                       "Name": [f"Surname{i}, Mr. Person" for i in range(n)], "Sex": sex, "Age": age,
                       "SibSp": np.minimum(rng.poisson(0.5, n), 8), "Parch": np.minimum(rng.poisson(0.4, n), 6),
                       "Ticket": [f"T{i % 600}" for i in range(n)], "Fare": fare,
                       "Cabin": np.where(rng.random(n) < 0.77, None, "C85"), "Embarked": rng.choice(["S", "C", "Q"], n, p=[.72, .19, .09])})
    df.loc[rng.random(n) < 0.2, "Age"] = np.nan
    df.loc[[61, 829], "Embarked"] = None
    return df


p = TMP / "train.csv"
titanic_like().to_csv(p, index=False)

# ---- cleaning
st = load_dataset(p, goal="predict survival", target="Survived")
raw_fare_max = st.df["Fare"].max()
clean_dataset(st, verbose=False)
df = st.df
check("binary Sex becomes ONE column", "Sex_male" in df.columns and "Sex_female" not in df.columns, str(list(df.columns)))
check("3-category Embarked keeps 3 columns", sum(c.startswith("Embarked_") for c in df.columns) == 3)
check("missing-value flag added for Age (20% missing)", "Age_was_missing" in df.columns and df["Age_was_missing"].sum() > 100)
check("no flag for Embarked (tiny share missing)", "Embarked_was_missing" not in df.columns)
check("Pclass / SibSp / Parch are not clipped", df["SibSp"].max() >= 3 and df["Parch"].max() >= 2 and set(df["Pclass"].unique()) == {1, 2, 3})
check("Fare keeps its real expensive tickets (>= 99th percentile)", df["Fare"].max() >= np.percentile(titanic_like()["Fare"], 99) * 0.98, str(df["Fare"].max()))
check("Fare max is still limited (extreme tail trimmed)", df["Fare"].max() <= raw_fare_max)
check("outlier decisions are logged once per column", sum(1 for l in st.log if l["action"] == "handle_outliers") <= 3, str([l['detail'] for l in st.log if l['action'] == 'handle_outliers']))
check("target untouched", set(df["Survived"].unique()) == {0, 1})
check("data is model-ready", not df.drop(columns=["Survived"]).isna().any().any())

# ---- EDA chart selection
facts = {"problem_type": "classification", "_ranked": ["Sex_male", "Sex_female", "Fare", "Pclass"],
         "redundant_pairs": [{"a": "Sex_male", "b": "Sex_female", "abs_corr": 1.0}]}
check("strongest_distinct skips mirror-image feature", strongest_distinct(facts, 2) == ["Sex_male", "Fare"], str(strongest_distinct(facts, 2)))
plan = [{"tool": "feature_distribution", "params": {"column": "Parch"}, "why": ""} for _ in range(10)]
out = ensure_top_charts(plan, facts)
check("top features always get a chart", {c["params"]["column"] for c in out if c["tool"] == "feature_vs_target"} == {"Sex_male", "Fare"})
check("chart limit respected after adding", len(out) <= config.EDA_MAX_CHARTS)

# ---- whole pipeline
r = run_pipeline(p, "Survived", "predict survival", TMP / "run", use_llm=False)
check("pipeline ok", r["ok"], r["error"])
m = r["model"]
names = [c["name"] for c in r["explain"]["features"]]
check("Sex appears once in the explanation", sum(n.startswith("Sex_") for n in names) == 1, str(names))
check("Sex is the top feature", names[0] == "Sex_male", str(names[:3]))
html = Path(r["report_file"]).read_text(encoding="utf-8")
check("report shows 'Naive guess' row, no 0.000 baseline row", "Naive guess" in html and "Baseline (always the common answer)" not in html)
check("charts for the strongest features exist", any("Sex_male" in c["title"] for c in r["eda"]["charts"]))
from adsa.model_agent import table_rows
tr = table_rows(m)
check("table_rows has exactly one naive row with the benchmark", sum(x["naive"] for x in tr) == 1 and abs([x for x in tr if x["naive"]][0]["cv"] - m["naive_baseline"]["value"]) < 1e-9)
check("AI facts contain no baseline-score-of-zero keys", "baseline_cv" not in __import__("adsa.model_agent", fromlist=["x"]).results_facts.__code__.co_consts)

# ---- explain facts: direction text + row counts
fx = r["explain"]
import joblib
b = joblib.load(Path(r["out_dir"]) / "model/best_model.joblib")
facts = _facts(st, b, fx["features"], pd.Series(fx["permutation"]), fx["agreement"], fx["method"], fx["warnings"])
check("explanation facts give a ready direction sentence", any("direction_text" in t for t in facts["top_features"]))
check("explanation facts include the test row count", facts["test_rows"] == len(b["X_test"]))

# ---- regularised (cautious) model: a nonlinear, noisy file where boosting memorises
rng = np.random.default_rng(2)
n = 400
noisy = pd.DataFrame({f"f{i}": rng.normal(size=n) for i in range(12)})
noisy["y"] = ((noisy["f0"] * noisy["f1"] + noisy["f2"] ** 2 - 1 + 1.0 * rng.normal(size=n)) > 0).astype(int)
q = TMP / "noisy.csv"
noisy.to_csv(q, index=False)
r2 = run_pipeline(q, "y", "", TMP / "run2", use_llm=False)
w = r2["model"]["winner"]
check("memorising data: pipeline ok", r2["ok"], r2["error"])
check("cautious version was used", w.get("regularized") is True, f"{w['name']} reg={w.get('regularized')}")
if w.get("regularized"):
    check("training score dropped (less memorising)", w["train_primary"] < w["reg_before"]["train"] - 0.05)
    check("cross-validation score did not get worse by more than the tolerance", w["cv_primary"] >= w["reg_before"]["cv"] - config.MODEL_REG_TOLERANCE - 1e-9)
    check("cautious version explained in findings", any("cautious version" in i["text"] for i in r2["model"]["insights"]))
    check("overfitting warning gone or smaller", not any("Overfitting" in x for x in r2["model"]["warnings"]) or w["train_primary"] - w["cv_primary"] < w["reg_before"]["train"] - w["reg_before"]["cv"])

print(f"\n{sum(results)}/{len(results)} checks passed in {time.time() - T0:.0f}s")
sys.exit(0 if all(results) else 1)
