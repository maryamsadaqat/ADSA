"""Tests for Step 5 (modelling): safe preparation, leakage guards, candidates, selection, fallback, saved files.

No internet or token needed: a FAKE language model returns scripted answers.
Run from the project folder:   python tests/test_modeling.py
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
from adsa import model_agent as MA
from adsa.ingestion import DatasetState, load_dataset
from adsa.llm import LLMError
from adsa.planner import clean_dataset
from adsa.tools import modeling as M
from adsa.tools.cleaning import ToolError

ROOT = Path(__file__).resolve().parent.parent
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


def prepared(path, target, goal="predict"):
    st = load_dataset(path, goal=goal, target=target)
    clean_dataset(st, verbose=False)
    return st


def state_from(df, target, goal="predict", mapping=None):
    st = DatasetState(df=df.copy(), source_name="t.csv", goal=goal, target=target)
    st.target_mapping = mapping or {}
    return st


def run(st, llm, name):
    return MA.run_modeling(st, llm, TMP / name, verbose=False)


def refused(fn):
    try:
        fn()
        return None
    except ToolError as e:
        return str(e)


churn = lambda: prepared(ROOT / "data/sample_churn.csv", "churn", "predict churn")
fraud = lambda: prepared(ROOT / "data/sample_fraud.xlsx", "label", "detect fraud")
rng = np.random.default_rng(5)

# ---------------------------------------------------------------- preparation + refusals
base = pd.DataFrame({"a": rng.normal(0, 1, 200), "b": rng.normal(0, 1, 200)})
base["y"] = (base["a"] + rng.normal(0, 0.5, 200) > 0).astype(int)
check("refuse: no target", refused(lambda: M.prepare_data(state_from(base, None))) is not None)
check("refuse: text target", "still text" in (refused(lambda: M.prepare_data(state_from(base.assign(y=np.where(base.y == 1, "yes", "no")), "y"))) or ""))
check("refuse: too few rows", "rows" in (refused(lambda: M.prepare_data(state_from(base.head(20), "y"))) or ""))
check("refuse: one class only", "one class" in (refused(lambda: M.prepare_data(state_from(base.assign(y=1), "y"))) or ""))
tiny = base.copy()
tiny.loc[tiny.index[:3], "y"] = 2
tiny.loc[tiny["y"] != 2, "y"] = (tiny.loc[tiny["y"] != 2, "y"]).astype(int)
check("refuse: a class with fewer than 5 rows", "fewer than" in (refused(lambda: M.prepare_data(state_from(tiny, "y"))) or ""))
check("refuse: only constant features", "constant" in (refused(lambda: M.prepare_data(state_from(pd.DataFrame({"a": 1.0, "b": 2.0, "y": [0, 1] * 100}), "y"))) or ""))
check("refuse: no numeric feature", "No numeric" in (refused(lambda: M.prepare_data(state_from(pd.DataFrame({"a": ["x", "y"] * 100, "y": [0, 1] * 100}), "y"))) or ""))

d = M.prepare_data(state_from(base, "y"))
check("split: no row is in both train and test", not set(d["X_train"].index) & set(d["X_test"].index))
check("split: sizes 80/20", abs(len(d["X_test"]) / 200 - 0.2) < 0.02)
check("split: class shares kept (stratified)", abs(d["y_train"].mean() - d["y_test"].mean()) < 0.05)
check("split: same seed gives same split", M.prepare_data(state_from(base, "y"))["X_test"].index.equals(d["X_test"].index))

leaky = base.assign(copy=base["y"] * 1.0)
d2 = M.prepare_data(state_from(leaky, "y"))
check("leakage: feature equal to the target is warned about", any("leakage" in w for w in d2["warnings"]))

dn = base.copy()
dn.loc[0:20, "a"] = np.nan
dn.loc[30, "b"] = np.inf
r = run(state_from(dn, "y"), None, "nan_inf")
check("missing/infinite values in features: handled by the imputer, no crash", r["winner"]["test"]["primary"] > 0)

# ---------------------------------------------------------------- pipeline safety (no leakage from SMOTE / scaling)
fr = fraud()
dfr = M.prepare_data(fr)
est = M.make_estimator("random_forest", "smote", dfr)
names = [n for n, _ in est.steps]
check("pipeline: SMOTE sits INSIDE the pipeline, before the model", names.index("smote") < names.index("model") and names[0] == "impute")
n_test_before = len(dfr["X_test"])
fitted = M.fit_final("random_forest", "smote", dfr)
check("SMOTE changes only training rows: test set untouched", len(dfr["X_test"]) == n_test_before and fitted.predict(dfr["X_test"]).shape[0] == n_test_before)
check("SMOTE not offered for regression", refused(lambda: M.make_estimator("linear_model", "smote", dict(dfr, problem="regression"))) is not None)
tiny_minor = dict(dfr, min_train_class=2)
check("SMOTE refused when the rare class is too small", M.smote_k(tiny_minor) is None and "smote" not in M.allowed_strategies("random_forest", tiny_minor))
check("imbalanced data offers class weights and SMOTE; balanced offers neither", set(M.allowed_strategies("linear_model", dfr)) == {"none", "class_weight", "smote"}
      and M.allowed_strategies("linear_model", M.prepare_data(state_from(base, "y"))) == ["none"])

# ---------------------------------------------------------------- full runs on different datasets
t = time.time()
rc = run(churn(), None, "churn_rules")
check("churn: runs in rules mode, winner chosen, files saved",
      rc["mode"] == "rules" and rc["winner"]["name"] and all((Path(rc["out_dir"]) / f).exists() for f in
                                                              ["model_comparison.csv", "results.json", "best_model.joblib", "model_report.html", "model_comparison.png", "confusion_matrix.png"]))
check("churn: winner is the best by cross-validation, not by test",
      rc["winner"]["name"] == max(rc["per_model_best"], key=lambda c: c["cv_primary"] + (0 if c["name"] != rc["winner"]["name"] else 0))["name"]
      or rc["winner"]["cv_primary"] >= max(c["cv_primary"] for c in rc["per_model_best"]) - config.MODEL_TIE - 1e-9)
check("churn: weak-signal data produces an honest warning", any("naive" in w for w in rc["warnings"]) or rc["beats_baseline"])
check("churn: baseline scores far below real models", rc["baseline"]["cv_primary"] < rc["winner"]["cv_primary"])
rc2 = run(churn(), None, "churn_rules2")
check("deterministic: two runs give identical scores", rc["winner"]["cv_primary"] == rc2["winner"]["cv_primary"] and rc["winner"]["test"]["primary"] == rc2["winner"]["test"]["primary"])
saved = joblib.load(Path(rc["out_dir"]) / "best_model.joblib")
check("saved model loads and predicts", saved["model"].predict(saved["X_test"]).shape[0] == len(saved["X_test"]) and saved["features"] == rc["data"]["features"])
js = json.loads((Path(rc["out_dir"]) / "results.json").read_text())
check("results.json is valid and has the winner", js["winner"]["name"] == rc["winner"]["name"])

rf = run(fraud(), None, "fraud_rules")
check("fraud: imbalance strategies were compared", {c["strategy"] for c in rf["candidates"]} >= {"none", "class_weight"})
check("fraud: accuracy trap explained", any("misleading" in i["text"] for i in rf["insights"]))
check("fraud: no-signal data is flagged", any("naive" in w for w in rf["warnings"]))

reg = pd.DataFrame({"x1": rng.normal(0, 1, 400), "x2": rng.uniform(0, 5, 400), "noise": rng.normal(0, 1, 400)})
reg["price"] = 10 + 4 * reg["x1"] + 2 * reg["x2"] + rng.normal(0, 0.5, 400)
rr = run(state_from(reg, "price", "predict price"), None, "reg")
check("regression: strong linear signal gives high R-squared", rr["winner"]["test"]["r2"] > 0.9 and rr["beats_baseline"])
check("regression: predicted-vs-actual chart saved", (Path(rr["out_dir"]) / "predicted_vs_actual.png").exists())

mc = pd.DataFrame({"a": rng.normal(0, 1, 450), "b": rng.normal(0, 1, 450)})
mc["y"] = np.where(mc["a"] > 0.4, 2, np.where(mc["b"] > 0, 1, 0))
rm = run(state_from(mc, "y", "classify", {"low": 0, "mid": 1, "high": 2}), None, "multi")
check("multiclass: macro-F1 used, three labels in the confusion matrix", rm["data"]["primary_metric"] == "f1_macro" and len(rm["winner"]["test"]["confusion"]) == 3)
check("multiclass: strong signal beats naive", rm["winner"]["test"]["primary"] > 0.8)

wide = pd.DataFrame(rng.normal(0, 1, (300, 60)), columns=[f"f{i}" for i in range(60)])
wide["y"] = (wide["f7"] * 2 + rng.normal(0, 0.5, 300) > 0).astype(int)
rw = run(state_from(wide, "y"), None, "wide")
check("60 features: finds the signal", rw["winner"]["test"]["primary"] > 0.7)

# ---------------------------------------------------------------- robustness: failures and settings
orig = M.HAVE_SMOTE
M.HAVE_SMOTE = False
r = run(fraud(), None, "no_smote")
M.HAVE_SMOTE = orig
check("SMOTE package missing: runs with class weights and says so", all(c["strategy"] != "smote" for c in r["candidates"]) and any("SMOTE was not available" in w for w in r["warnings"]))

orig_make = M.make_estimator


def broken(model, strategy, data):
    if model == "random_forest":
        raise ToolError("random forest exploded")
    return orig_make(model, strategy, data)


M.make_estimator = broken
r = run(churn(), None, "crash")
M.make_estimator = orig_make
check("a crashing model is dropped with a reason, the run continues", r["failed"] and r["winner"]["model"] != "random_forest" and any("Dropped" in w for w in r["warnings"]))

orig_cv = M.cross_validate_model
M.cross_validate_model = lambda m, s, d: (_ for _ in ()).throw(ToolError("all broken")) if m != "dummy" else orig_cv(m, s, d)
check("all candidates failing: clear refusal", "No candidate" in (refused(lambda: run(churn(), None, "allfail")) or ""))
M.cross_validate_model = orig_cv

orig_tune = M.tune
M.tune = lambda m, s, d: {"params": {"model__C": 10}, "cv_primary": 0.99} if m == "linear_model" else orig_tune(m, s, d)
r = run(churn(), None, "tune_ok")
M.tune = orig_tune
check("tuning accepted only when it clearly helps (and params are applied)", r["winner"]["tuned"] and r["winner"]["tuned_params"] == {"model__C": 10})
M.tune = lambda m, s, d: (_ for _ in ()).throw(ToolError("tuning broke"))
r = run(churn(), None, "tune_fail")
M.tune = orig_tune
check("tuning failure is ignored, untuned model kept", not r["winner"]["tuned"])

old = config.MODEL_CV_MAX_ROWS
config.MODEL_CV_MAX_ROWS = 300
r = run(churn(), None, "bigcv")
config.MODEL_CV_MAX_ROWS = old
check("large training set: cross-validation sampled, warning shown", any("sample" in w for w in r["warnings"]))

check("tie-break prefers the simpler (earlier) candidate", MA._pick([{"cv_primary": 0.700, "name": "simple"}, {"cv_primary": 0.701, "name": "complex"}])["name"] == "simple"
      and MA._pick([{"cv_primary": 0.70, "name": "simple"}, {"cv_primary": 0.72, "name": "complex"}])["name"] == "complex")
check("naive baseline for rare-class data uses the 'always rare' guess", MA.naive_baseline(dfr, {"cv_primary": 0.0})["value"] > 0.0
      and MA.naive_baseline(M.prepare_data(state_from(reg, "price")), {"cv_primary": -0.01})["value"] == -0.01)

# ---------------------------------------------------------------- LLM scenarios
plan_ok = json.dumps({"reasoning": "Small balanced data; compare simple and tree models.", "models": ["linear_model", "random_forest", "gradient_boosting"],
                      "strategies": ["none"], "tune": False})
interp = json.dumps({"insights": ["The chosen model scores 0.639 in cross-validation.", "It is 99.9% accurate."]})
llm = FakeLLM(plan_ok, interp)
r = run(churn(), llm, "llm_ok")
ai = [i for i in r["insights"] if i["source"] == "llm"]
check("LLM plan: mode llm, chosen models run, 2 calls", r["mode"] == "llm" and {c["model"] for c in r["candidates"]} == set(M.MODEL_NAMES) and llm.calls == 2)
check("LLM findings: true number verified, invented number flagged", len(ai) == 2 and ai[0]["verified"] and not ai[1]["verified"])
check("LLM plan without tuning: tuning skipped", not r["winner"]["tuned"])

two = json.dumps({"reasoning": "keep it small", "models": ["linear_model", "random_forest"], "strategies": ["none"], "tune": False})
r = run(churn(), FakeLLM(two, "{}"), "llm_two_models_small")
check("small data: rules add the missing model family (all three compared)", {c["model"] for c in r["candidates"]} == set(M.MODEL_NAMES) and r["mode"] == "hybrid")
_old = config.MODEL_COMPARE_ALL_MAX_ROWS
config.MODEL_COMPARE_ALL_MAX_ROWS = 0
r = run(churn(), FakeLLM(two, "{}"), "llm_two_models_big")
config.MODEL_COMPARE_ALL_MAX_ROWS = _old
check("large data: the AI's smaller model list is respected", {c["model"] for c in r["candidates"]} == {"linear_model", "random_forest"} and r["mode"] == "llm")

bad = json.dumps({"reasoning": "x", "models": ["deep_neural_net", "magic"], "strategies": ["voodoo"], "tune": False})
r = run(churn(), FakeLLM(bad, "{}"), "llm_bad_names")
check("LLM invented models: ignored, rules top up (hybrid)", r["mode"] == "hybrid" and len(r["candidates"]) >= 2 and any("unknown model" in n for n in r["plan"]["notes"]))

only_none = json.dumps({"reasoning": "keep it simple", "models": ["linear_model", "gradient_boosting"], "strategies": ["none"], "tune": False})
r = run(fraud(), FakeLLM(only_none, "{}"), "llm_none_on_imbalanced")
check("LLM ignores imbalance: rules add class_weight/SMOTE", {c["strategy"] for c in r["candidates"]} >= {"class_weight"} and r["mode"] == "hybrid")

r = run(churn(), FakeLLM("not json"), "llm_garbage")
check("LLM garbage: rule-based plan, still finishes", r["mode"] == "rules" and "no usable plan" in (r["fallback_reason"] or "") and r["winner"]["name"])
r = run(churn(), FakeLLM(LLMError("network down")), "llm_down")
check("LLM down: rule-based plan, reason recorded", r["mode"] == "rules" and "network down" in r["fallback_reason"])
r = run(churn(), FakeLLM("```json\n" + plan_ok + "\n```", "- The chosen model reaches 0.639 in cross-validation.\n- It beats the naive guess only slightly."), "llm_fence_bullets")
check("LLM fenced plan + bullet findings both accepted", r["mode"] == "llm" and sum(1 for i in r["insights"] if i["source"] == "llm") == 2)
r = run(churn(), FakeLLM(plan_ok, LLMError("rate limit")), "llm_interp_fail")
check("AI findings failing does not break the run", r["mode"] == "llm" and r["insights_note"] and any(i["source"] == "rules" for i in r["insights"]))
r = run(churn(), FakeLLM(json.dumps({"models": "random_forest", "strategies": ["none"]}), json.dumps({"models": ["linear_model", "random_forest"], "strategies": ["none"], "tune": False}), "{}"), "llm_shape")
check("LLM wrong shape: retried once, then accepted", r["mode"] in ("llm", "hybrid") and len(r["candidates"]) >= 2)

st = churn()
before = st.df.copy()
run(st, None, "nochange")
check("regression findings give errors in plain numbers with a relative size", any("% of the average value" in i["text"] for i in rr["insights"]))
check("modelling never changes the cleaned data", st.df.equals(before))
html = (TMP / "llm_ok" / "model_report.html").read_text()
check("html report shows chosen model, table and unverified flag", "Chosen model" in html and "unverified" in html and "<table>" in html)

print(f"\n{sum(results)}/{len(results)} checks passed   ({time.time() - T0:.0f}s)")
sys.exit(0 if all(results) else 1)
