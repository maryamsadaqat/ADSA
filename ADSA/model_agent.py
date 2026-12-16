"""The modelling agent (Step 5).

    DATA     : split first (train / locked test), build features
    REASON   : the language model designs the experiment (which models, which imbalance strategies, tune or not)
    ACT      : cross-validate every candidate on the TRAINING part, pick the winner, tune it, final exam on the test part
    REFLECT  : rule-based checks (beats the baseline? overfitting? stable? possible leakage?) -> warnings
    EXPLAIN  : computed findings + AI findings whose numbers are checked against the results
    SAFETY   : bad plan / model down -> rule-based plan; a crashing candidate is dropped with a reason
"""
import contextlib
import json
import re
from pathlib import Path

import joblib
import numpy as np

from adsa import config
from adsa.eda_agent import _bullets, check_insight
from adsa.ingestion import DatasetState
from adsa.llm import LLMError, extract_json
from adsa.tools import modeling as M
from adsa.tools.cleaning import ToolError

SYSTEM_PROMPT = """You are the modelling brain of an autonomous data-science agent. The data is cleaned and split.
You do not see rows. You see FACTS about the training data and a menu. Design the experiment.

RULES
1. Reply with ONE JSON object and nothing else.
2. "models": choose at least 2 names from the menu (more is fine).
3. "strategies": choose from none, class_weight, smote. "none" is always compared. If the target is imbalanced,
   include class_weight and smote so the best way to handle imbalance is found by experiment, not guessed.
4. "tune": true to fine-tune the winning model (slower), false to skip. With under 300 training rows prefer false.
5. Never invent names that are not in the menu.

ANSWER FORMAT
{"reasoning": "1-3 short sentences: what you noticed in the facts and why you chose this experiment",
 "models": ["linear_model", "random_forest"], "strategies": ["none", "class_weight"], "tune": true}"""

INTERPRET_PROMPT = """You are the explanation brain of a data-science agent. Below are RESULTS of a model comparison.
Write 3 to 5 findings for a beginner, each ONE short sentence (max 35 words).
RULES: copy every number exactly from RESULTS (never invent or recompute numbers). Say whether the best model is
meaningfully better than the baseline. Explain what the main metric means for the user's goal. Mention any warning.
The ONLY baseline is naive_guess_score; never mention a baseline score of 0. Describe the results; do not certify them (never say results are "good enough to use"). Do not claim causes. Reply with ONE JSON object only: {"insights": ["...", "..."]}"""


@contextlib.contextmanager
def _bigger_answers():
    old = config.LLM_MAX_TOKENS
    config.LLM_MAX_TOKENS = max(old, config.MODEL_LLM_MAX_TOKENS)
    try:
        yield
    finally:
        config.LLM_MAX_TOKENS = old


def _clean(o):
    """Make results JSON-safe (numpy numbers and arrays)."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def _num(x) -> str:
    """Readable number: 2583.768 -> 2,584 ; 0.8834 -> 0.883."""
    x = float(x)
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3f}"


def _r(x, n=3):
    return None if x is None else round(float(x), n)


# ------------------------------------------------------------------ PLAN
def default_plan(data: dict) -> dict:
    strategies = sorted({s for m in M.MODEL_NAMES for s in M.allowed_strategies(m, data)}, key=M.STRATEGIES.index)
    return {"reasoning": "", "models": list(M.MODEL_NAMES), "strategies": strategies,
            "tune": len(data["X_train"]) >= config.MODEL_TUNE_MIN_ROWS}


def plan_facts(state: DatasetState, data: dict) -> dict:
    f = {"goal": state.goal, "target": state.target, "problem_type": data["problem"], "train_rows": int(len(data["X_train"])),
         "test_rows": int(len(data["X_test"])), "features": len(data["features"]), "cv_folds": data["cv_folds"],
         "main_metric": data["primary_text"], "smote_available": bool(M.HAVE_SMOTE and M.smote_k(data) is not None)
         if data["problem"] == "classification" else False}
    if data["problem"] == "classification":
        f["classes_in_training"] = {data["labels"][k]: v for k, v in data["train_counts"].items()}
        f["imbalance_ratio"] = data["imbalance_ratio"]
        f["is_imbalanced"] = data["is_imbalanced"]
    return f


def validate_plan(plan: dict, data: dict) -> tuple:
    """Keep only valid names; top up with rules where the model's plan is too thin. Returns (plan, notes)."""
    notes = []
    models = []
    for m in plan.get("models", []):
        if m in M.MODEL_NAMES and m not in models:
            models.append(m)
        elif m != "dummy":
            notes.append(f"unknown model '{m}' ignored")
    if len(models) < 2:
        for m in M.MODEL_NAMES:
            if m not in models and len(models) < 2:
                models.append(m)
        notes.append("fewer than 2 valid models: rules added more")
    if len(data["X_train"]) <= config.MODEL_COMPARE_ALL_MAX_ROWS:
        missing = [m for m in M.MODEL_NAMES if m not in models]
        if missing:
            models += missing
            notes.append(f"small data: rules also compared {', '.join(missing)} (cheap to try, and boosting is often the strongest on tables)")
    models = [m for m in M.MODEL_NAMES if m in models]
    strategies = ["none"]
    for s in plan.get("strategies", []):
        if s in M.STRATEGIES and s not in strategies:
            strategies.append(s)
        elif s not in M.STRATEGIES:
            notes.append(f"unknown strategy '{s}' ignored")
    if data["is_imbalanced"]:
        for s in ("class_weight", "smote"):
            if s not in strategies and s in {x for m in models for x in M.allowed_strategies(m, data)}:
                strategies.append(s)
                notes.append(f"imbalanced target: rules added '{s}' to the experiment")
    strategies = [s for s in M.STRATEGIES if s in strategies]
    return {"reasoning": plan.get("reasoning", ""), "models": models, "strategies": strategies,
            "tune": bool(plan.get("tune", True))}, notes


def parse_plan(text: str) -> dict:
    data = extract_json(text)
    if not isinstance(data, dict):
        raise ValueError("answer is not a JSON object")
    for key in ("models", "strategies"):
        v = data.get(key, [])
        if not isinstance(v, list) or not all(isinstance(i, str) for i in v):
            raise ValueError(f"'{key}' must be a list of names")
    return {"reasoning": str(data.get("reasoning", "")), "models": data.get("models", []),
            "strategies": data.get("strategies", ["none"]), "tune": bool(data.get("tune", True))}


def ask_plan(llm, state, data) -> dict:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "MENU:\n" + M.model_menu() + "\n\nFACTS:\n" +
             json.dumps(plan_facts(state, data), separators=(",", ":")) + "\n\nReply with the JSON object now."}]
    last = ""
    for _ in range(1 + config.LLM_RETRIES):
        m = list(msgs)
        if last:
            m.append({"role": "user", "content": f"Your previous answer was unusable ({last}). Reply with ONE valid JSON object."})
        with _bigger_answers():
            text = llm.chat(m)
        try:
            return parse_plan(text)
        except ValueError as e:
            last = str(e)
    raise LLMError(f"model gave no usable plan after {1 + config.LLM_RETRIES} tries ({last})")


# ------------------------------------------------------------------ RUN
def naive_baseline(data: dict, baseline: dict) -> dict:
    """The strongest no-skill guess: for a yes/no target that is the better of 'always the common class' and
    'always the rare class' (whose F1 is 2p/(1+p), p = share of the rare class). Anything a model scores must beat this."""
    best = {"value": baseline["cv_primary"], "text": "always predicting the average" if data["problem"] == "regression" else "always giving the common answer"}
    if data["problem"] == "classification" and data["n_classes"] == 2:
        p = data["train_counts"][1] / sum(data["train_counts"].values())
        allpos = 2 * p / (1 + p)
        if allpos > best["value"]:
            best = {"value": allpos, "text": f"always predicting '{data['labels'][1]}'"}
    return best


def table_rows(res: dict) -> list:
    """Rows for the model table: the dummy model is shown as the 'naive guess' with the benchmark score (not a confusing 0.000)."""
    nb, w, rows = res.get("naive_baseline"), res["winner"], []
    for t in sorted(res["test_table"], key=lambda t: -t["cv_primary"]):
        if t["model"] == "dummy":
            if nb:
                rows.append({"name": f"Naive guess ({nb['text']})", "cv": nb["value"], "test": None, "chosen": False, "naive": True})
            continue
        rows.append({"name": t["name"], "cv": t["cv_primary"], "test": t["test"].get("primary"), "chosen": t["name"] == w["name"], "naive": False, "t": t})
    return sorted(rows, key=lambda r: -r["cv"])


def _pick(rows):
    """Best row; a rival must be better by more than the tie margin (so the simpler, earlier candidate wins ties)."""
    best = None
    for r in rows:
        if best is None or r["cv_primary"] > best["cv_primary"] + config.MODEL_TIE:
            best = r
    return best


def run_modeling(state: DatasetState, llm=None, out_dir="outputs/model", verbose=True) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    say = print if verbose else (lambda *a, **k: None)
    data = M.prepare_data(state)                      # ToolError here = clear refusal (caller prints it)
    problem = data["problem"]
    state.record("model_start", f"{problem}: {len(data['X_train'])} train / {len(data['X_test'])} test rows, "
                                f"{len(data['features'])} features, metric {data['primary_text']}.")

    # ---- REASON: plan
    mode, fallback_reason, plan_notes = "rules", None, []
    plan = default_plan(data)
    if llm is not None:
        try:
            raw = ask_plan(llm, state, data)
            plan, plan_notes = validate_plan(raw, data)
            mode = "hybrid" if plan_notes else "llm"
            state.record("llm_reasoning", plan["reasoning"] or "(no reasoning given)")
            say(f"\nLLM reasoning: {plan['reasoning']}")
            for n in plan_notes:
                say(f"  [rules] {n}")
        except LLMError as e:
            fallback_reason = str(e)
            state.record("llm_unavailable", fallback_reason)
            say(f"\n[!] LLM problem: {fallback_reason}\n[fallback] rule-based experiment plan")
    else:
        fallback_reason = "LLM not used"
    if not plan["reasoning"]:
        plan["reasoning"] = "Rule-based plan: compare all models and every applicable imbalance strategy."

    # ---- ACT: cross-validate
    say(f"\nCross-validating on {len(data['X_train'])} training rows ({data['cv_folds']} folds), metric: {data['primary_text']}")
    failed, cands = [], []
    try:
        baseline = M.cross_validate_model("dummy", "none", data)
    except ToolError as e:
        raise ToolError(f"Even the baseline model could not run: {e}")
    say(f"  [OK] {baseline['name']}: {baseline['cv_primary']:.3f}")
    skipped_strats = []
    for model in plan["models"]:
        for strat in M.allowed_strategies(model, data):
            if strat not in plan["strategies"]:
                continue
            try:
                r = M.cross_validate_model(model, strat, data)
                cands.append(r)
                say(f"  [OK] {r['name']}: {r['cv_primary']:.3f} (+/- {r['cv_std']:.3f})")
            except ToolError as e:
                failed.append({"name": M.variant_name(model, strat, problem), "reason": str(e)})
                say(f"  [DROPPED] {e}")
    for s in plan["strategies"]:
        if s != "none" and not any(c["strategy"] == s for c in cands) and not any(s in f["name"].lower() for f in failed):
            skipped_strats.append(s)
    if not cands:
        raise ToolError("No candidate model could be evaluated: " + "; ".join(f["reason"] for f in failed))

    # best variant per model, then overall winner (chosen by cross-validation only)
    per_model = [_pick([c for c in cands if c["model"] == m]) for m in M.MODEL_NAMES if any(c["model"] == m for c in cands)]
    winner = dict(_pick(per_model))
    winner.update({"tuned": False, "tuned_params": None, "cv_primary_untuned": winner["cv_primary"]})
    state.record("model_selected", f"{winner['name']} (cv {winner['cv_primary']:.3f})")

    # ---- REFLECT / IMPROVE: tune the winner
    if plan["tune"] and len(data["X_train"]) >= config.MODEL_TUNE_MIN_ROWS:
        try:
            tuned = M.tune(winner["model"], winner["strategy"], data)
            gain = tuned["cv_primary"] - winner["cv_primary"]
            if gain >= config.MODEL_TUNE_MIN_GAIN:
                winner.update({"tuned": True, "tuned_params": tuned["params"], "cv_primary": tuned["cv_primary"]})
                say(f"  [TUNED] {winner['name']}: {winner['cv_primary_untuned']:.3f} -> {tuned['cv_primary']:.3f}")
            else:
                say(f"  [TUNING] no real gain ({gain:+.3f}); keeping default settings")
        except ToolError as e:
            say(f"  [TUNING SKIPPED] {e}")
    state.record("model_tuning", f"tuned={winner['tuned']}")

    # ---- IMPROVE: if the winner memorises its training rows, try a more cautious version of it
    winner["regularized"] = False
    if winner["model"] in M.REGULARIZED and len(data["X_train"]) >= config.MODEL_TUNE_MIN_ROWS:
        try:
            est0 = M.fit_final(winner["model"], winner["strategy"], data, winner["tuned_params"])
            train0 = M.primary_score(est0, data["X_train"], data["y_train"], data)
            gap0 = train0 - winner["cv_primary"]
            if gap0 > config.MODEL_OVERFIT_GAP:
                reg = M.tune(winner["model"], winner["strategy"], data, grid=M.REGULARIZED[winner["model"]])
                if reg["cv_primary"] >= winner["cv_primary"] - config.MODEL_REG_TOLERANCE:
                    est1 = M.fit_final(winner["model"], winner["strategy"], data, reg["params"])
                    train1 = M.primary_score(est1, data["X_train"], data["y_train"], data)
                    if train1 - reg["cv_primary"] < gap0:
                        winner.update({"tuned": True, "regularized": True, "tuned_params": reg["params"], "cv_primary": reg["cv_primary"],
                                       "reg_before": {"train": train0, "cv": winner["cv_primary_untuned"] if not winner["tuned"] else winner["cv_primary"]}})
                        say(f"  [CAUTIOUS VERSION] memorising cut: training {train0:.3f} -> {train1:.3f}, cross-validation now {reg['cv_primary']:.3f}")
                        state.record("model_regularized", f"training score {train0:.3f} -> {train1:.3f}; cv {reg['cv_primary']:.3f}")
                    else:
                        say("  [CAUTIOUS VERSION] did not reduce memorising; kept the original")
                else:
                    say("  [CAUTIOUS VERSION] lost too much cross-validation score; kept the original")
        except ToolError as e:
            say(f"  [CAUTIOUS VERSION SKIPPED] {e}")

    # ---- final exam (test part, used once) + overfitting check
    test_rows, models_fitted, warnings_ = [], {}, list(data["warnings"])
    exam = [("dummy", "none", None, baseline)] + [(m["model"], m["strategy"], winner["tuned_params"] if (m["name"] == winner["name"] and winner["tuned"]) else None, m)
                                                  for m in per_model]
    for model, strat, params, row in exam:
        try:
            est = M.fit_final(model, strat, data, params)
            tm = M.test_metrics(est, data)
            models_fitted[(model, strat)] = est
            test_rows.append({"name": row["name"], "model": model, "strategy": strat, "cv_primary": winner["cv_primary"] if (model, strat) == (winner["model"], winner["strategy"]) else row["cv_primary"],
                              "cv_std": row["cv_std"], "test": tm})
        except Exception as e:
            failed.append({"name": row["name"], "reason": f"final fit failed: {type(e).__name__}: {str(e)[:120]}"})
    wkey = (winner["model"], winner["strategy"])
    if wkey not in models_fitted:
        raise ToolError("The winning model could not be fitted on the full training data: " +
                        "; ".join(f["reason"] for f in failed if f["name"] == winner["name"]))
    best_est = models_fitted[wkey]
    winner["test"] = next(t["test"] for t in test_rows if (t["model"], t["strategy"]) == wkey)
    winner["train_primary"] = M.primary_score(best_est, data["X_train"], data["y_train"], data)
    base_test = next((t["test"] for t in test_rows if t["model"] == "dummy"), {})

    # ---- REFLECT: warnings
    naive = naive_baseline(data, baseline)
    margin = winner["cv_primary"] - naive["value"]
    beats = margin >= config.MODEL_BASELINE_MARGIN
    if not beats:
        auc = winner["test"].get("roc_auc")
        auc_txt = f" (its ROC-AUC on the final exam is {auc:.2f}; 0.50 means no skill)" if auc is not None else ""
        warnings_.append(f"The best model is not clearly better than a naive guess ({winner['cv_primary']:.3f} vs {naive['value']:.3f}, "
                         f"{naive['text']}){auc_txt}. The features may carry little signal for this goal.")
    gap = winner["train_primary"] - winner["cv_primary"]
    if gap > config.MODEL_OVERFIT_GAP:
        warnings_.append(f"Overfitting: the model scores {winner['train_primary']:.3f} on its own training rows but {winner['cv_primary']:.3f} "
                         "on unseen folds. It memorises more than it generalises.")
    if abs(winner["cv_primary"] - winner["test"]["primary"]) > config.MODEL_STABILITY_GAP:
        warnings_.append(f"Unstable: the cross-validation score ({winner['cv_primary']:.3f}) and the final-exam score "
                         f"({winner['test']['primary']:.3f}) differ a lot. The test set may be small or the data noisy.")
    if M.HAVE_SMOTE is False and data["is_imbalanced"]:
        warnings_.append("SMOTE was not available (package 'imbalanced-learn' missing or incompatible); only class weights were tried.")
    if data["skipped_columns"]:
        warnings_.append(f"Non-numeric columns were ignored: {data['skipped_columns']}.")
    if len(data["X_train"]) > config.MODEL_CV_MAX_ROWS:
        warnings_.append(f"Cross-validation used a sample of {config.MODEL_CV_MAX_ROWS} training rows to stay fast; the final fit used all rows.")
    for f in failed:
        warnings_.append(f"Dropped: {f['name']} ({f['reason'][:140]})")

    # imbalance effect (computed)
    imb = None
    if data["is_imbalanced"]:
        plain = [c for c in cands if c["strategy"] == "none"]
        other = [c for c in cands if c["strategy"] != "none"]
        if plain and other:
            bp, bo = max(plain, key=lambda c: c["cv_primary"]), max(other, key=lambda c: c["cv_primary"])
            imb = {"best_without": bp["name"], "score_without": bp["cv_primary"], "best_with": bo["name"], "score_with": bo["cv_primary"]}

    # ---- charts
    charts = []
    rows_for_chart = [dict(c) for c in per_model]      # the naive guess is drawn as a line, not as a confusing 0.000 bar
    rows_for_chart = [dict(r, name=r["name"]) for r in rows_for_chart]
    if winner["tuned"]:
        for r in rows_for_chart:
            if r["name"] == winner["name"]:
                r["cv_primary"] = winner["cv_primary"]
    charts.append({"file": M.chart_comparison(rows_for_chart, winner["name"], data, out_dir, naive),
                   "title": "Model comparison", "caption": f"Best: {winner['name']} ({winner['cv_primary']:.3f}). Naive guess ({naive['text']}): {naive['value']:.3f}."})
    if problem == "classification":
        title = f"Final exam: {winner['name']}"
        charts.append({"file": M.chart_confusion(winner["test"]["confusion"], data, title, out_dir), "title": "Confusion matrix (test rows)",
                       "caption": "Rows = what was true, columns = what the model predicted. Cells show counts and the share of each true class."})
    else:
        charts.append({"file": M.chart_pred_vs_actual(data["y_test"], winner["test"]["_pred"], f"Final exam: {winner['name']}", out_dir),
                       "title": "Predicted vs actual (test rows)", "caption": "Points close to the line are good predictions."})

    # ---- findings: computed (always) + AI (optional, number-checked)
    insights = [{"text": t, "source": "rules", "verified": True, "unmatched": []}
                for t in rule_insights(state, data, winner, baseline, base_test, imb, beats, naive)]
    facts = results_facts(state, data, winner, baseline, base_test, test_rows, warnings_, imb, naive)
    insight_note = ""
    if llm is not None and mode in ("llm", "hybrid"):
        try:
            with _bigger_answers():
                text = llm.chat([{"role": "system", "content": INTERPRET_PROMPT},
                                 {"role": "user", "content": "RESULTS:\n" + json.dumps(facts, separators=(",", ":"))}])
            try:
                d = extract_json(text)
                ai = d.get("insights") if isinstance(d, dict) else None
                ai = [str(i).strip() for i in ai if str(i).strip()][:5] if isinstance(ai, list) else []
            except ValueError:
                ai = _bullets(text)
            if not ai:
                insight_note = "the model returned no findings"
            insights = [{"text": t, "source": "llm", **check_insight(t, facts)} for t in ai] + insights
        except LLMError as e:
            insight_note = f"AI findings request failed: {e}"
        if insight_note:
            say(f"  [!] No AI findings: {insight_note}")
            state.record("ai_findings_missing", insight_note)

    # ---- save
    comparison = [{"name": baseline["name"], "cv_primary": baseline["cv_primary"], "cv_std": baseline["cv_std"]}] + \
                 [{**{f"cv_{k}": v for k, v in c["cv_metrics"].items() if k != "primary"},
                   "name": c["name"] + (" (tuned)" if (winner["tuned"] and c["name"] == winner["name"]) else ""),
                   "cv_primary": winner["cv_primary"] if (winner["tuned"] and c["name"] == winner["name"]) else c["cv_primary"], "cv_std": c["cv_std"]} for c in cands]
    import pandas as pd
    pd.DataFrame(comparison).round(4).to_csv(out_dir / "model_comparison.csv", index=False)
    try:                                                      # row-by-row final-exam predictions the user can open in Excel
        Xt = data["X_test"]
        pred = best_est.predict(Xt)
        tp = Xt.copy()
        if problem == "classification":
            lab = data["labels"]
            tp.insert(0, "actual", [lab.get(int(v), v) for v in data["y_test"]])
            tp.insert(1, "predicted", [lab.get(int(v), v) for v in pred])
            tp.insert(2, "correct", (np.asarray(data["y_test"]) == np.asarray(pred)).astype(int))
            if data["n_classes"] == 2:
                tp.insert(3, f"probability_of_{lab.get(1, 1)}", np.round(best_est.predict_proba(Xt)[:, 1], 4))
        else:
            tp.insert(0, "actual", np.asarray(data["y_test"]))
            tp.insert(1, "predicted", np.round(pred, 2))
            tp.insert(2, "error", np.round(pred - np.asarray(data["y_test"]), 2))
        tp.to_csv(out_dir / "test_predictions.csv", index=False)
    except Exception as e:
        warnings_.append(f"The predictions file could not be written: {type(e).__name__}: {str(e)[:100]}")
    joblib.dump({"model": best_est, "name": winner["name"], "features": data["features"], "problem": problem, "labels": data["labels"],
                 "primary_metric": data["primary_metric"], "target": state.target,
                 "X_train": data["X_train"], "X_test": data["X_test"], "y_train": data["y_train"], "y_test": data["y_test"]},
                out_dir / "best_model.joblib")
    result = {"mode": mode, "fallback_reason": fallback_reason, "plan": dict(plan, notes=plan_notes),
              "data": {k: data[k] for k in ("problem", "features", "skipped_columns", "labels", "n_rows", "cv_folds", "primary_metric",
                                            "primary_text", "imbalance_ratio", "is_imbalanced") if k in data} |
                      {"train_rows": int(len(data["X_train"])), "test_rows": int(len(data["X_test"])),
                       "train_counts": data.get("train_counts"), "smote_used_available": bool(M.HAVE_SMOTE)},
              "baseline": {**baseline, "test": base_test}, "naive_baseline": naive, "candidates": cands, "failed": failed, "per_model_best": per_model,
              "winner": winner, "test_table": test_rows, "beats_baseline": bool(beats), "imbalance_effect": imb,
              "warnings": warnings_, "insights": insights, "charts": charts, "insights_note": insight_note, "out_dir": str(out_dir)}
    result = _clean(result)
    (out_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out_dir / "model_report.html").write_text(render_html(state, result), encoding="utf-8")
    state.record("model_done", f"winner {winner['name']}, test {data['primary_text']} {winner['test']['primary']:.3f}")
    return result


# ------------------------------------------------------------------ findings
def rule_insights(state, data, w, base, base_test, imb, beats, naive) -> list:
    t, name = w["test"], w["name"]
    out = [f"Setup: {len(data['X_train'])} rows to learn from and {len(data['X_test'])} rows held back as the final exam; "
           f"models were compared with {data['cv_folds']}-fold cross-validation using {data['primary_text']}."]
    if data["problem"] == "regression":
        mean = float(data["y_train"].mean())
        rel = f" (about {100 * t['mae'] / abs(mean):.0f}% of the average value {_num(mean)})" if mean else ""
        out.append(f"Best model: {name}. Cross-validation R-squared {w['cv_primary']:.3f}; final exam R-squared {t['r2']:.3f}, "
                   f"average error {_num(t['mae'])}{rel}, typical error (RMSE) {_num(t['rmse'])}. Naive guess (always the average) R-squared: {naive['value']:.3f}.")
    else:
        pos = data["labels"].get(1, "1")
        out.append(f"Best model: {name}. Cross-validation {data['primary_text']} {w['cv_primary']:.3f}; final exam {t['primary']:.3f} "
                   f"(naive guess, {naive['text']}: {naive['value']:.3f}).")
        if data["n_classes"] == 2:
            out.append(f"On the final exam it found {100 * t['recall']:.0f}% of the real '{pos}' cases (recall) and "
                       f"{100 * t['precision']:.0f}% of its '{pos}' alarms were correct (precision); overall accuracy {100 * t['accuracy']:.0f}%.")
            if data["is_imbalanced"] and base_test.get("accuracy") is not None:
                out.append(f"Accuracy alone is misleading here: always guessing the common class already gives {100 * base_test['accuracy']:.0f}% accuracy.")
    if imb:
        out.append(f"Handling imbalance: best score without it {imb['score_without']:.3f} ({imb['best_without']}), "
                   f"with it {imb['score_with']:.3f} ({imb['best_with']}).")
    if w.get("regularized"):
        rb = w["reg_before"]
        out.append(f"The first version memorised its training rows (training score {rb['train']:.3f} vs cross-validation {rb['cv']:.3f}), "
                   f"so a more cautious version (shallower trees, stronger penalty) was used; its cross-validation score is {w['cv_primary']:.3f}.")
    elif w["tuned"]:
        out.append(f"Tuning improved the winner from {w['cv_primary_untuned']:.3f} to {w['cv_primary']:.3f}.")
    if not beats:
        out.append("The model barely beats the naive guess, so treat its predictions with caution.")
    return out


def results_facts(state, data, w, base, base_test, test_rows, warnings_, imb, naive) -> dict:
    f = {"goal": state.goal, "target": state.target, "problem_type": data["problem"], "main_metric": data["primary_text"],
         "train_rows": int(len(data["X_train"])), "test_rows": int(len(data["X_test"])),
         "naive_guess_score": _r(naive["value"]), "naive_guess_is": naive["text"],
         "models": [{"name": t["name"], "cv": _r(t["cv_primary"]), "test": _r(t["test"].get("primary"))} for t in test_rows if t["model"] != "dummy"],
         "winner": {"name": w["name"], "cv": _r(w["cv_primary"]), "cv_std": _r(w["cv_std"]), "test": _r(w["test"]["primary"]),
                    "train_score": _r(w["train_primary"]), "tuned": w["tuned"]},
         "warnings": [x[:160] for x in warnings_[:4]]}
    for k in ("accuracy", "precision", "recall", "roc_auc", "mae", "rmse"):
        if w["test"].get(k) is not None:
            f["winner"]["test_" + k] = _r(w["test"][k])
    if data["problem"] == "regression":
        f["average_target_value"] = _r(data["y_train"].mean(), 2)
    if data["problem"] == "classification":
        f["classes"] = {data["labels"][k]: v for k, v in data["train_counts"].items()}
        f["imbalance_ratio"] = data["imbalance_ratio"]
    if imb:
        f["imbalance_effect"] = {k: (_r(v) if isinstance(v, float) else v) for k, v in imb.items()}
    return f


# ------------------------------------------------------------------ HTML
def render_html(state, res) -> str:
    import html
    e = html.escape
    d, w = res["data"], res["winner"]
    def fmt(v):
        return "-" if v is None else f"{v:.3f}"
    head = ["Model", f"CV {d['primary_text']}", "Test score"] + (["Test precision", "Test recall", "Test accuracy"] if d["problem"] == "classification" else ["Test MAE", "Test RMSE"])
    trs = ""
    for r in table_rows(res):
        if r["naive"]:
            trs += f"<tr><td>{e(r['name'])}</td><td>{fmt(r['cv'])}</td><td>-</td>" + "<td>-</td>" * (3 if d["problem"] == "classification" else 2) + "</tr>"
            continue
        tt = r["t"]["test"]
        extra = [tt.get("precision"), tt.get("recall"), tt.get("accuracy")] if d["problem"] == "classification" else [tt.get("mae"), tt.get("rmse")]
        cls = ' class="win"' if r["chosen"] else ""
        trs += f"<tr{cls}><td>{e(r['name'])}{' (chosen)' if r['chosen'] else ''}</td><td>{fmt(r['cv'])}</td><td>{fmt(tt.get('primary'))}</td>" + \
               "".join(f"<td>{fmt(x)}</td>" for x in extra) + "</tr>"
    li = lambda i: f"<li>{e(i['text'])}" + ("" if i["verified"] else f' <span class="warn">unverified: {e(", ".join(i["unmatched"]))}</span>') + "</li>"
    ai = "".join(li(i) for i in res["insights"] if i["source"] == "llm")
    comp = "".join(li(i) for i in res["insights"] if i["source"] == "rules")
    warns = "".join(f"<li>{e(x)}</li>" for x in res["warnings"])
    cards = "".join(f'<figure><img src="{e(c["file"])}" alt="{e(c["title"])}"><figcaption><b>{e(c["title"])}.</b> {e(c["caption"])}</figcaption></figure>' for c in res["charts"])
    mode = {"llm": "AI designed the experiment", "hybrid": "AI + rule-based corrections", "rules": "rule-based plan"}[res["mode"]]
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ADSA model report</title><style>
:root{{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--line:#e7e6e2;--warn:#b45309;--hl:#e8f1fd}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--line:#383835;--warn:#fbbf24;--hl:#1c2f47}}}}
body{{background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif;margin:0 auto;max-width:960px;padding:24px 16px}}
h1{{font-size:1.5rem;margin:0 0 4px}}h2{{font-size:1.1rem;margin-top:28px}}p.meta{{color:var(--ink2);margin:0}}
li{{margin:6px 0}}.warn{{color:var(--warn);font-size:.85em}}table{{border-collapse:collapse;width:100%;font-size:.9rem;display:block;overflow-x:auto}}
td,th{{border-bottom:1px solid var(--line);padding:6px 10px;text-align:left;white-space:nowrap}}tr.win td{{background:var(--hl);font-weight:600}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:20px}}
figure{{margin:0;border:1px solid var(--line);border-radius:8px;padding:10px}}img{{width:100%;height:auto;border-radius:4px;background:#fcfcfb}}
figcaption{{color:var(--ink2);font-size:.9rem;margin-top:8px}}
</style></head><body>
<h1>Model comparison: {e(state.source_name)}</h1>
<p class="meta">Goal: {e(state.goal or '-')} &middot; target: {e(str(state.target))} &middot; {d['train_rows']} train / {d['test_rows']} test rows &middot; mode: {e(mode)}</p>
<h2>Chosen model: {e(w['name'])}</h2>
<ul>{comp}</ul>{'<h2>AI interpretation</h2><ul>' + ai + '</ul>' if ai else ''}
{'<h2>Warnings</h2><ul>' + warns + '</ul>' if warns else ''}
<h2>All models</h2><table><tr>{''.join(f'<th>{e(h)}</th>' for h in head)}</tr>{trs}</table>
<p class="meta">Models were chosen by cross-validation on training rows only. The test score is a one-time final exam.</p>
<h2>Charts</h2><div class="grid">{cards}</div></body></html>"""
