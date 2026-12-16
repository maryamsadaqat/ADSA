"""Tests for Step 6 (explainability). No internet needed: a FAKE language model returns scripted answers.
Run from the project folder:   python tests/test_explain.py
"""
import json
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adsa import config
from adsa import explain_agent as EA
from adsa.ingestion import DatasetState
from adsa.llm import LLMError
from adsa.tools import explain as X
from adsa.tools import modeling as M
from adsa.tools.cleaning import ToolError

TMP = Path(tempfile.mkdtemp())
results = []
T0 = time.time()


def check(name, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"   {detail}" if (detail and not cond) else ""))


class FakeLLM:
    model = "fake-llm"

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), 0

    def chat(self, messages):
        self.calls += 1
        a = self.answers[min(self.calls - 1, len(self.answers) - 1)]
        if isinstance(a, Exception):
            raise a
        return a


def make_df(problem, n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"signal": rng.normal(size=n), "helper": rng.normal(size=n), "noise": rng.normal(size=n)})
    z = 2.0 * df["signal"] - 0.8 * df["helper"] + rng.normal(scale=0.5, size=n)
    if problem == "regression":
        df["y"] = 10 + 5 * z
    elif problem == "multiclass":
        df["y"] = pd.cut(z, [-99, -1, 1, 99], labels=[0, 1, 2]).astype(int)
    else:
        df["y"] = (z > 0).astype(int)
    return df


def build(problem, model, strategy="none", name="d", imbalanced=False):
    df = make_df(problem, n=600)
    if imbalanced:
        df["y"] = (df["signal"] * 2 - 0.8 * df["helper"] > 2.2).astype(int)
    st = DatasetState(df=df, source_name=name, goal="predict y")
    st.target = "y"
    data = M.prepare_data(st)
    est = M.fit_final(model, strategy, data)
    d = TMP / f"{name}_{problem}_{model}"
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": est, "name": M.variant_name(model, strategy, data["problem"]),
                 "features": data["features"], "problem": data["problem"], "labels": data["labels"],
                 "primary_metric": data["primary_metric"], "target": "y",
                 "X_train": data["X_train"], "X_test": data["X_test"], "y_train": data["y_train"], "y_test": data["y_test"]},
                d / "best_model.joblib")
    return st, d


# ---- every model family x problem type
for problem in ("classification", "regression", "multiclass"):
    for model in M.MODEL_NAMES:
        label = f"{problem}/{model}"
        st, d = build(problem, model, name=f"{problem}_{model}")
        try:
            r = EA.run_explaining(st, None, d, TMP / f"out_{problem}_{model}", verbose=False)
            ok = True
        except Exception as e:
            ok, r = False, {"error": repr(e)}
        check(f"{label}: runs", ok, r.get("error", ""))
        if not ok:
            continue
        check(f"{label}: SHAP used", r["method"].startswith("SHAP"), r["method"])
        check(f"{label}: finds the true driver", r["features"][0]["name"] == "signal", str([f['name'] for f in r["features"]]))
        check(f"{label}: noise is last or near-last", [f["name"] for f in r["features"]].index("noise") >= 1)
        check(f"{label}: shares add to ~100", abs(sum(f["share_pct"] for f in r["features"]) - 100) < 1)
        check(f"{label}: charts exist", len(r["charts"]) >= 1 and all((TMP / f"out_{problem}_{model}" / c["file"]).exists() for c in r["charts"]))
        check(f"{label}: report files", all((TMP / f"out_{problem}_{model}" / f).exists() for f in ("explain_report.json", "explain_report.html")))
        if problem != "multiclass":
            top = r["features"][0]
            check(f"{label}: direction is 'up' for signal", top["direction"] == "up", str(top["direction"]))
            hlp = [f for f in r["features"] if f["name"] == "helper"][0]
            check(f"{label}: direction is 'down' for helper", hlp["direction"] in ("down", "mixed"), str(hlp["direction"]))
            check(f"{label}: has local cases", len(r["cases"]) >= 1)
        else:
            check(f"{label}: multiclass has no direction", r["features"][0]["direction"] is None)

# ---- imbalance strategies (SMOTE / class weights) must not break the explanation
for strat in ("class_weight", "smote"):
    for model in ("linear_model", "random_forest"):
        st, d = build("classification", model, strat, name=f"imb_{strat}_{model}", imbalanced=True)
        r = EA.run_explaining(st, None, d, TMP / f"out_imb_{strat}_{model}", verbose=False)
        check(f"imbalanced {strat}/{model}: top feature is signal", r["features"][0]["name"] == "signal", str([f['name'] for f in r['features']]))

# ---- SHAP missing / failing -> permutation only
st, d = build("classification", "random_forest", name="fallback")
saved = X.HAVE_SHAP
X.HAVE_SHAP = False
r = EA.run_explaining(st, None, d, TMP / "out_noshap", verbose=False)
X.HAVE_SHAP = saved
check("no SHAP: falls back to permutation", r["method"] == "Permutation importance" and r["features"][0]["name"] == "signal")
check("no SHAP: warns", any("SHAP was not used" in w for w in r["warnings"]))
check("no SHAP: still has a chart", len(r["charts"]) == 1)

# ---- bad inputs
try:
    X.load_bundle(TMP / "nothing.joblib")
    check("missing model file refused", False)
except ToolError:
    check("missing model file refused", True)
bad = TMP / "bad.joblib"
joblib.dump({"x": 1}, bad)
try:
    X.load_bundle(bad)
    check("wrong format refused", False)
except ToolError:
    check("wrong format refused", True)

# ---- AI findings are number-checked
st, d = build("classification", "random_forest", name="ai")
good = json.dumps({"insights": ["The model relies most on 'signal' and 'helper'; the methods agree."]})
r = EA.run_explaining(st, FakeLLM(good), d, TMP / "out_ai1", verbose=False)
ai = [i for i in r["insights"] if i["source"] == "llm"]
check("AI finding without numbers is verified", len(ai) == 1 and ai[0]["verified"])
share = r["features"][0]["share_pct"]
good2 = json.dumps({"insights": [f"'signal' carries {share}% of the total impact."]})
ai = [i for i in EA.run_explaining(st, FakeLLM(good2), d, TMP / "out_ai2", verbose=False)["insights"] if i["source"] == "llm"]
check("AI finding with a true number is verified", ai and ai[0]["verified"], str(ai))
bad2 = json.dumps({"insights": ["'signal' carries 97.3% of the total impact."]})
ai = [i for i in EA.run_explaining(st, FakeLLM(bad2), d, TMP / "out_ai3", verbose=False)["insights"] if i["source"] == "llm"]
check("AI finding with an invented number is flagged", ai and not ai[0]["verified"])
r = EA.run_explaining(st, FakeLLM(LLMError("boom")), d, TMP / "out_ai4", verbose=False)
check("LLM error: run still completes with rule findings", r["insights"] and "failed" in r["insights_note"])
r = EA.run_explaining(st, FakeLLM("- The model uses signal most, then helper a little."), d, TMP / "out_ai5", verbose=False)
check("bullet answer accepted", any(i["source"] == "llm" for i in r["insights"]))
r = EA.run_explaining(st, FakeLLM("sorry I cannot"), d, TMP / "out_ai6", verbose=False)
check("empty AI answer: note given", r["insights_note"] != "")

# ---- warnings
st, d = build("classification", "random_forest", name="dom")
b = joblib.load(d / "best_model.joblib")
ag = EA.agreement(["a", "b", "c"], pd.Series([0.0, 0.0, 0.0], index=["a", "b", "c"]))
check("agreement: zero permutation = unclear", ag["level"] == "unclear")
ag = EA.agreement(["a", "b", "c"], pd.Series([0.3, 0.2, 0.1, 0.0], index=["a", "b", "c", "d"]))
check("agreement: same top 3 = agree", ag["level"] == "agree")
ag = EA.agreement(["a", "b", "c"], pd.Series([0.3, 0.2, 0.1], index=["x", "y", "z"]))
check("agreement: different = disagree", ag["level"] == "disagree")

# ---- baseline model refused
st, d = build("classification", "random_forest", name="dummy")
b = joblib.load(d / "best_model.joblib")
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
dm = Pipeline([("model", DummyClassifier())]).fit(b["X_train"], b["y_train"])
b["model"] = dm
joblib.dump(b, d / "best_model.joblib")
try:
    EA.run_explaining(st, None, d, TMP / "out_dummy", verbose=False)
    check("naive baseline model is refused", False)
except ToolError:
    check("naive baseline model is refused", True)

print(f"\n{sum(results)}/{len(results)} checks passed in {time.time() - T0:.0f}s")
sys.exit(0 if all(results) else 1)
