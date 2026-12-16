"""Tests for Step 7 (pipeline, report, Streamlit app). No internet: runs with rules only or a fake language model.
Run:  python tests/test_app.py
"""
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from adsa.llm import LLMError
from adsa.pipeline import run_pipeline

TMP = Path(tempfile.mkdtemp())
results = []
T0 = time.time()


def check(name, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"   {detail}" if (detail and not cond) else ""))


class FakeLLM:
    model = "fake"

    def chat(self, messages):
        raise LLMError("offline")


# ---- full run, rules only
log = []
r = run_pipeline(ROOT / "data/sample_churn.csv", "churn", "predict churn", TMP / "a", use_llm=False, progress=lambda k, m: log.append(k))
check("full run ok", r["ok"], r["error"])
check("all five stages done", all(s["status"] == "done" for s in r["stages"].values()), str({k: s["status"] for k, s in r["stages"].items()}))
check("progress reported for every stage", set(log) == {"load", "clean", "eda", "model", "explain"})
rep = Path(r["report_file"])
text = rep.read_text(encoding="utf-8")
check("final report exists and embeds charts", rep.exists() and text.count("data:image/png;base64") >= 8)
check("report has all sections", all(h in text for h in ("1. Summary", "3. Data cleaning", "5. Models compared", "6. Why the model", "7. Limits", "8. Decision log")))
check("decision log saved", (TMP / "a/decision_log.json").exists())
check("no raw 'nan' or 'None' text in report", " nan " not in text and ">None<" not in text)

# ---- AI that is offline: pipeline still finishes
r = run_pipeline(ROOT / "data/sample_churn.csv", "churn", "", TMP / "b", llm=FakeLLM())
check("offline AI: run still completes", r["ok"], r["error"])
check("offline AI: reason is visible", r["clean"]["fallback_reason"] is not None or r["clean"]["mode"] != "llm")

# ---- fraud (excel, imbalanced)
r = run_pipeline(ROOT / "data/sample_fraud.xlsx", "label", "detect fraud", TMP / "c", use_llm=False)
check("excel imbalanced data runs", r["ok"], r["error"])

# ---- bad inputs
r = run_pipeline(TMP / "missing.csv", "x", "", TMP / "d", use_llm=False)
check("missing file: clear error, no crash", not r["ok"] and "not found" in r["error"].lower(), r["error"])
r = run_pipeline(ROOT / "data/sample_churn.csv", "nope", "", TMP / "e", use_llm=False)
check("wrong target column: clear error", not r["ok"] and "nope" in r["error"], r["error"])
r = run_pipeline(ROOT / "data/sample_churn.csv", "", "", TMP / "f", use_llm=False)
check("no target: clear error", not r["ok"] and "target" in r["error"].lower(), r["error"])
bad = TMP / "x.txt"
bad.write_text("hello")
r = run_pipeline(bad, "a", "", TMP / "g", use_llm=False)
check("unsupported file type refused", not r["ok"] and "Unsupported" in r["error"], r["error"])
tiny = TMP / "tiny.csv"
pd.DataFrame({"a": range(10), "y": [0, 1] * 5}).to_csv(tiny, index=False)
r = run_pipeline(tiny, "y", "", TMP / "h", use_llm=False)
check("tiny file refused without crash", not r["ok"] and r["error"], r["error"])
one = TMP / "one.csv"
pd.DataFrame({"a": range(100), "y": [1] * 100}).to_csv(one, index=False)
r = run_pipeline(one, "y", "", TMP / "i", use_llm=False)
check("single-class target: model stage fails politely, report still written", not r["ok"] and r["stages"]["model"]["status"] == "failed"
      and r["stages"]["explain"]["status"] == "skipped" and r["report_file"] is not None, r["error"])

# ---- regression + multiclass via the whole pipeline
import numpy as np
rng = np.random.default_rng(1)
n = 300
df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "cat": rng.choice(["a", "b", "c"], n)})
df["price"] = 50 + 10 * df["x1"] + rng.normal(size=n)
df["grade"] = pd.cut(df["x1"] + 0.3 * rng.normal(size=n), [-9, -0.5, 0.5, 9], labels=["low", "mid", "high"]).astype(str)
p = TMP / "mix.csv"
df.to_csv(p, index=False)
r = run_pipeline(p, "price", "predict price", TMP / "j", use_llm=False)
check("regression end to end", r["ok"] and r["explain"]["features"][0]["name"] == "x1", r["error"])
r = run_pipeline(p, "grade", "predict grade", TMP / "k", use_llm=False)
check("multiclass text target end to end", r["ok"], r["error"])

# ---- Streamlit app (headless)
from streamlit.testing.v1 import AppTest
at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
check("app starts with no exception", not at.exception, str(at.exception))
check("app shows the title", any("ADSA" in t.value for t in at.title))
check("app asks for an upload first", any("Upload a file" in i.value for i in at.sidebar.info))

print(f"\n{sum(results)}/{len(results)} checks passed in {time.time() - T0:.0f}s")
sys.exit(0 if all(results) else 1)
