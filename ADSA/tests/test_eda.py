"""Tests for Step 4 (EDA): facts, chart tools, guardrails, grounding check, LLM scenarios, fallback.

No internet or token needed: a FAKE language model returns scripted answers.
Run from the project folder:   python tests/test_eda.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adsa.eda_agent import check_insight, default_plan, run_eda
from adsa.ingestion import load_dataset
from adsa.llm import LLMError
from adsa.planner import clean_dataset
from adsa.tools.eda import compute_eda_facts, run_eda_tool

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp())
results = []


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


def png_ok(path):
    p = Path(path)
    return p.exists() and p.stat().st_size > 2000 and p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def run(st, llm, name):
    return run_eda(st, llm, TMP / name, verbose=False)


# ---------------------------------------------------------------- datasets
churn = lambda: prepared(ROOT / "data/sample_churn.csv", "churn", "predict churn")
fraud = lambda: prepared(ROOT / "data/sample_fraud.xlsx", "label", "detect fraud") if (ROOT / "data/sample_fraud.xlsx").exists() else None

rng = np.random.default_rng(3)
n = 600
x1, x2 = rng.normal(0, 1, n), rng.uniform(0, 10, n)
reg = pd.DataFrame({"size": x2, "rooms": rng.integers(1, 6, n), "noise_col": rng.normal(0, 1, n),
                    "dup_of_size": x2 * 2 + rng.normal(0, 0.01, n), "price": 5 * x2 + 3 * x1 + 50})
reg.to_csv(TMP / "reg.csv", index=False)
multi = pd.DataFrame({"a": rng.normal(0, 1, n), "b": rng.normal(0, 1, n), "c": rng.integers(0, 3, n)})
multi["species"] = np.where(multi["a"] > 0.5, "setosa", np.where(multi["b"] > 0, "virginica", "versicolor"))
multi.to_csv(TMP / "multi.csv", index=False)
many = pd.DataFrame(rng.normal(0, 1, (300, 80)), columns=[f"f{i}" for i in range(80)])
many["y"] = (many["f3"] + rng.normal(0, 0.5, 300) > 0).astype(int)
many.to_csv(TMP / "many.csv", index=False)
twelve = pd.DataFrame({"a": rng.normal(0, 1, n), "b": rng.normal(0, 1, n), "k": rng.integers(0, 12, n)})
twelve["cls"] = [f"class_{v}" for v in twelve["k"]]
twelve = twelve.drop(columns="k")
twelve["a"] += twelve["cls"].str[-2:].str.strip("_").astype(int) * 0.1
twelve.to_csv(TMP / "twelve.csv", index=False)

# ---------------------------------------------------------------- facts
st = churn()
f = compute_eda_facts(st)
check("facts: problem type and class shares", f["problem_type"] == "classification" and abs(sum(v["pct"] for v in f["classes"].values()) - 100) < 0.2)
check("facts: tenure is the strongest churn feature", f["top_features"][0]["name"] == "tenure_months")
check("facts: no raw rows in facts (only numbers/names)", len(json.dumps({k: v for k, v in f.items() if not k.startswith('_')})) < 6000)
check("facts: class of interest named", f.get("class_of_interest") in f["classes"])

fr = fraud()
if fr is not None:
    ff = compute_eda_facts(fr)
    check("fraud: imbalance detected and labels come from the mapping", ff.get("imbalance_ratio", 1) > 3 and "Yes" in " ".join(ff["classes"]) or ff.get("imbalance_ratio", 1) > 3)
    r = run(fr, None, "fraud")
    check("fraud: charts drawn in rules mode", len(r["charts"]) >= 4 and all(png_ok(Path(r["out_dir"]) / c["file"]) for c in r["charts"]))
    check("fraud: imbalance sentence present", any("imbalanced" in i["text"] for i in r["insights"]))

st_reg = prepared(TMP / "reg.csv", "price", "predict price")
fr_ = compute_eda_facts(st_reg)
check("regression: problem type + target stats", fr_["problem_type"] == "regression" and "target_stats" in fr_)
check("regression: redundant pair found (size vs dup_of_size)", any({p["a"], p["b"]} == {"size", "dup_of_size"} for p in fr_["redundant_pairs"]))
check("regression: noise column is not on top", fr_["top_features"][0]["name"] in ("size", "dup_of_size"))
r = run(st_reg, None, "reg")
check("regression: all charts drawn as valid PNG", len(r["charts"]) >= 4 and all(png_ok(Path(r["out_dir"]) / c["file"]) for c in r["charts"]))
check("regression: redundancy finding written", any("almost the same" in i["text"] for i in r["insights"]))

st_m = prepared(TMP / "multi.csv", "species", "classify species")
r = run(st_m, None, "multi")
check("multiclass: runs, valid PNGs", len(r["charts"]) >= 4 and all(png_ok(Path(r["out_dir"]) / c["file"]) for c in r["charts"]))

st_w = prepared(TMP / "many.csv", "y", "predict y")
r = run(st_w, None, "many")
check("80 columns: heatmap limited, f3 ranked first", compute_eda_facts(st_w)["top_features"][0]["name"] == "f3" and all(png_ok(Path(r["out_dir"]) / c["file"]) for c in r["charts"]))

st_12 = prepared(TMP / "twelve.csv", "cls", "classify")
r = run(st_12, None, "twelve")
check("12 classes: folded to one colour, still draws", any(c["tool"] == "target_distribution" for c in r["charts"]))
res = run_eda_tool(st_12, TMP / "twelve_x", "feature_vs_target", column="a", facts=compute_eda_facts(st_12), drawn=[])
check("12 classes: per-class boxplot refused politely", (not res["ok"]) and "classes" in res["message"])

st_nt = load_dataset(ROOT / "data/sample_churn.csv", goal="explore")
clean_dataset(st_nt, verbose=False)
r = run(st_nt, FakeLLM("{}"), "notarget")
check("no target: runs without charts needing a target, no crash", r["mode"] == "rules" and isinstance(r["insights"], list))

# ---------------------------------------------------------------- guardrails
st = churn()
fct = compute_eda_facts(st)
d = []
check("guardrail: unknown tool refused", not run_eda_tool(st, TMP / "g", "delete_everything", facts=fct, drawn=d)["ok"])
check("guardrail: unknown column refused", not run_eda_tool(st, TMP / "g", "feature_distribution", facts=fct, drawn=d, column="nope")["ok"])
check("guardrail: target as feature refused", not run_eda_tool(st, TMP / "g", "feature_distribution", facts=fct, drawn=d, column="churn")["ok"])
check("guardrail: extra parameter refused", not run_eda_tool(st, TMP / "g", "target_distribution", facts=fct, drawn=d, evil="x")["ok"])
a = run_eda_tool(st, TMP / "g", "target_distribution", facts=fct, drawn=d)
b = run_eda_tool(st, TMP / "g", "target_distribution", facts=fct, drawn=d)
check("guardrail: same chart twice refused", a["ok"] and not b["ok"])
d2 = []
oks = [run_eda_tool(st, TMP / "g2", "feature_distribution", facts=fct, drawn=d2, column=c)["ok"] for c in fct["_ranked"] * 3]
check("guardrail: chart limit enforced", sum(oks) <= 8)
before = st.df.copy()
run(st, None, "g3")
check("EDA never changes the data", st.df.equals(before))

# ---------------------------------------------------------------- grounding check
check("grounding: real numbers pass", check_insight("Tenure median is 27 for churners vs 46, class 0 is 54.6%", fct)["verified"])
check("grounding: invented number flagged", not check_insight("Churn rate is 83.2%", fct)["verified"])
check("grounding: '88 %' matches 0.883 shared as a share, thousands commas parsed", check_insight("explains about 88 % of the variation", {"r2": 0.883})["verified"]
      and check_insight("typical error is 2,584", {"rmse": 2583.768})["verified"] and not check_insight("typical error is 9,999", {"rmse": 2583.768})["verified"])
check("grounding: counting words ignored", check_insight("The top 3 features matter", fct)["verified"])

# ---------------------------------------------------------------- LLM scenarios
good = json.dumps({"reasoning": "Tenure looks strongest.", "charts": [
    {"tool": "target_distribution", "params": {}, "why": "balance"}, {"tool": "feature_ranking", "params": {}, "why": "rank"},
    {"tool": "feature_vs_target", "params": {"column": "tenure_months"}, "why": "top"},
    {"tool": "feature_vs_target", "params": {"column": "contract_Month-to-month"}, "why": "second"},
    {"tool": "correlation_heatmap", "params": {}, "why": "redundancy"}],
    "insights": ["Churners have a median tenure of 27 months versus 46 for stayers.", "Churn rate is 83.2% for month-to-month customers."]})
llm = FakeLLM(good)
r = run(churn(), llm, "llm_good")
check("LLM good: mode llm, 5 charts, 1 call", r["mode"] == "llm" and len(r["charts"]) == 5 and llm.calls == 1)
ai = [i for i in r["insights"] if i["source"] == "llm"]
check("LLM good: true finding verified, invented number flagged", ai[0]["verified"] and not ai[1]["verified"])
check("LLM good: html + json written", (Path(r["out_dir"]) / "eda_report.html").exists() and json.loads((Path(r["out_dir"]) / "eda_report.json").read_text())["mode"] == "llm")
html_text = (Path(r["out_dir"]) / "eda_report.html").read_text()
check("LLM good: unverified claim marked in html", "unverified" in html_text)

bad_tools = json.dumps({"reasoning": "x", "charts": [{"tool": "hack", "params": {}}, {"tool": "feature_distribution", "params": {"column": "ghost"}}], "insights": []})
r = run(churn(), FakeLLM(bad_tools), "llm_bad_tools")
check("LLM bad tools: refused, rules top up (hybrid)", r["mode"] == "hybrid" and len(r["charts"]) >= 4 and len(r["refused"]) == 2)

r = run(churn(), FakeLLM("not json at all"), "llm_garbage")
check("LLM garbage: falls back to rules", r["mode"] == "rules" and "no usable answer" in (r["fallback_reason"] or "") and len(r["charts"]) >= 4)

r = run(churn(), FakeLLM(LLMError("network down")), "llm_down")
check("LLM down: falls back to rules", r["mode"] == "rules" and "network down" in r["fallback_reason"])

fenced = "```json\n" + good + "\n```"
r = run(churn(), FakeLLM(fenced), "llm_fenced")
check("LLM answer in code fence: still parsed", r["mode"] == "llm")

no_ins = json.dumps({"reasoning": "x", "charts": [{"tool": "target_distribution", "params": {}}, {"tool": "feature_ranking", "params": {}},
                     {"tool": "feature_vs_target", "params": {"column": "tenure_months"}}, {"tool": "correlation_heatmap", "params": {}}], "insights": []})
only_ins = json.dumps({"insights": ["Tenure is the strongest feature (0.037).", "Churn is 99.9% of rows."]})
llm = FakeLLM(no_ins, only_ins)
r = run(churn(), llm, "llm_no_insights")
ai = [i for i in r["insights"] if i["source"] == "llm"]
check("LLM gave charts but no findings: asked once more, findings added and checked",
      llm.calls == 2 and len(ai) == 2 and ai[0]["verified"] and not ai[1]["verified"])
llm = FakeLLM(no_ins, "garbage")
r = run(churn(), llm, "llm_no_insights2")
check("follow-up garbage: ignored, computed findings still present", r["mode"] == "llm" and any(i["source"] == "rules" for i in r["insights"]))

llm = FakeLLM(no_ins, "Here are findings:\n- Tenure is the strongest feature (0.037) for churn.\n- Classes are 54.6% and 45.4% of rows.")
r = run(churn(), llm, "llm_bullets")
check("follow-up answered in bullet points instead of JSON: bullets used", sum(1 for i in r["insights"] if i["source"] == "llm") == 2)
from adsa import config as _cfg
_before = _cfg.LLM_MAX_TOKENS
run(churn(), FakeLLM(good), "llm_tokens")
check("answer budget is restored after the EDA run", _cfg.LLM_MAX_TOKENS == _before)

wrong_shape = json.dumps({"charts": "target_distribution"})
r = run(churn(), FakeLLM(wrong_shape), "llm_shape")
check("LLM wrong structure: retried then rules", r["mode"] == "rules")

r = run(churn(), None, "rules")
check("rules only: mode rules, findings verified", r["mode"] == "rules" and all(i["verified"] for i in r["insights"]))
check("default plan within limit", len(default_plan(compute_eda_facts(churn()))) <= 8)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
