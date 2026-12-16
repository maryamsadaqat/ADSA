"""Step 7: the whole agent in one call.  load -> inspect + clean -> EDA -> model -> explain -> final report.

Every stage runs inside its own safety net: if one stage fails the run keeps going where it can, and the
reason is shown instead of a crash. Used by run_all.py (terminal) and app.py (Streamlit).
"""
import json
import time
from datetime import datetime
from pathlib import Path

from adsa import config
from adsa.agent import run_agent
from adsa.eda_agent import run_eda
from adsa.explain_agent import run_explaining
from adsa.ingestion import DatasetError, load_dataset
from adsa.llm import LLMError, make_client
from adsa.model_agent import run_modeling
from adsa.planner import clean_dataset
from adsa.report import build_report
from adsa.tools.cleaning import ToolError

STAGES = [("load", "Reading the file"), ("clean", "Inspecting and cleaning the data"), ("eda", "Exploring the data and drawing charts"),
          ("model", "Training and comparing models"), ("explain", "Explaining the chosen model")]


def _normalize_actions(actions: list, default_source: str) -> list:
    out = []
    for a in actions:
        out.append({"tool": a.get("tool", "?"), "ok": bool(a.get("ok")), "result": a.get("result", a.get("message", "")),
                    "why": a.get("why", ""), "source": a.get("source", default_source)})
    return out


def run_pipeline(path, target, goal="", out_dir="outputs/run", use_llm=True, progress=None, llm=None) -> dict:
    """Run everything. Returns a dict with the result of every stage and the path of the final report."""
    def tell(stage, msg):
        if progress:
            try:
                progress(stage, msg)
            except Exception:
                pass

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run = {"ok": False, "error": None, "stages": {k: {"label": v, "status": "waiting", "message": "", "seconds": 0.0} for k, v in STAGES},
           "started": datetime.now().strftime("%Y-%m-%d %H:%M"), "llm": None, "llm_note": "", "target": target, "goal": goal or f"predict {target}",
           "clean": None, "eda": None, "model": None, "explain": None, "state": None, "report_file": None, "out_dir": str(out_dir)}

    def stage(key, status, message="", t0=None):
        s = run["stages"][key]
        s["status"], s["message"] = status, message
        if t0 is not None:
            s["seconds"] = round(time.time() - t0, 1)
        tell(key, message or s["label"])

    # ---- language model (optional)
    if llm is None and use_llm:
        try:
            llm = make_client()
        except LLMError as e:
            run["llm_note"] = f"AI not available ({str(e)[:140]}). The run uses rules only."
    run["llm"] = getattr(llm, "model", None) if llm else None

    # ---- 1. load
    t0 = time.time()
    tell("load", STAGES[0][1])
    if not target:
        run["error"] = "Please choose the column you want to predict (the target)."
        stage("load", "failed", run["error"], t0)
        return run
    try:
        state = load_dataset(path, goal=run["goal"], target=target)
    except DatasetError as e:
        run["error"] = str(e)
        stage("load", "failed", run["error"], t0)
        return run
    except Exception as e:                     # never show a traceback to the user
        run["error"] = f"Unexpected problem while reading the file: {type(e).__name__}: {str(e)[:150]}"
        stage("load", "failed", run["error"], t0)
        return run
    run["state"] = state
    n_loaded, cols_loaded = len(state.df), state.df.shape[1]
    stage("load", "done", f"{n_loaded} rows x {cols_loaded} columns", t0)

    # ---- 2. clean
    t0 = time.time()
    tell("clean", STAGES[1][1])
    try:
        if llm:
            res = run_agent(state, llm, verbose=False)
            actions = _normalize_actions(res["actions"], "llm")
        else:
            res = clean_dataset(state, verbose=False)
            res["mode"], res["fallback_reason"] = "rules", None
            actions = _normalize_actions([{"tool": a["tool"], "ok": a["ok"], "result": a["message"], "why": a.get("why", ""), "source": "rules"}
                                          for a in res["actions"]], "rules")
        run["clean"] = {"mode": res["mode"], "fallback_reason": res.get("fallback_reason"), "ready": res["status"]["ready"],
                        "problems": res["status"].get("problems", []), "notes": res.get("notes", []), "actions": actions,
                        "rows_before": n_loaded, "rows_after": len(state.df), "cols_before": cols_loaded, "cols_after": state.df.shape[1]}
        stage("clean", "done", f"{n_loaded} -> {len(state.df)} rows", t0)
    except Exception as e:
        run["clean"] = {"mode": "failed", "ready": False, "problems": [f"{type(e).__name__}: {str(e)[:150]}"], "notes": [], "actions": [],
                        "rows_before": n_loaded, "rows_after": len(state.df), "cols_before": cols_loaded, "cols_after": state.df.shape[1]}
        stage("clean", "failed", run["clean"]["problems"][0], t0)

    # ---- 3. EDA (failure here does not stop modelling)
    t0 = time.time()
    tell("eda", STAGES[2][1])
    try:
        run["eda"] = run_eda(state, llm, out_dir / "eda", verbose=False)
        stage("eda", "done", f"{len(run['eda']['charts'])} charts", t0)
    except Exception as e:
        stage("eda", "failed", f"{type(e).__name__}: {str(e)[:150]}", t0)

    # ---- 4. model
    t0 = time.time()
    tell("model", STAGES[3][1])
    try:
        run["model"] = run_modeling(state, llm, out_dir / "model", verbose=False)
        w = run["model"]["winner"]
        stage("model", "done", f"{w['name']}: {run['model']['data']['primary_text']} {w['test']['primary']:.3f} on the test rows", t0)
    except ToolError as e:
        stage("model", "failed", str(e), t0)
        run["error"] = f"Modelling stopped: {e}"
    except Exception as e:
        stage("model", "failed", f"{type(e).__name__}: {str(e)[:150]}", t0)
        run["error"] = f"Modelling failed: {type(e).__name__}: {str(e)[:150]}"

    # ---- 5. explain (only when there is a model)
    t0 = time.time()
    if run["model"]:
        tell("explain", STAGES[4][1])
        try:
            run["explain"] = run_explaining(state, llm, out_dir / "model", out_dir / "explain", verbose=False)
            stage("explain", "done", f"top feature: {run['explain']['features'][0]['name']}", t0)
        except ToolError as e:
            stage("explain", "failed", str(e), t0)
        except Exception as e:
            stage("explain", "failed", f"{type(e).__name__}: {str(e)[:150]}", t0)
    else:
        stage("explain", "skipped", "no model to explain", t0)

    # ---- report + decision log
    try:
        (out_dir / "decision_log.json").write_text(json.dumps(state.log, indent=2, default=str), encoding="utf-8")
        run["report_file"] = str(build_report(run, state, out_dir))
    except Exception as e:
        run["error"] = (run["error"] or "") + f" The final report could not be written: {type(e).__name__}: {str(e)[:120]}"
    run["ok"] = bool(run["model"]) and run["report_file"] is not None
    return run
