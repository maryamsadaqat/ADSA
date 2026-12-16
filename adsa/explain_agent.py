"""Step 6 agent: explains WHY the chosen model predicts what it predicts.

Flow: load the saved model -> SHAP (direction + size) and permutation importance (independent cross-check)
-> compare the two -> charts -> plain-language findings written by rules (always) and by the AI (optional,
every number checked against the facts) -> saved report.

Honest limits: the explanations describe what the MODEL uses, not what causes the outcome in real life.
"""
import contextlib
import html
import json
from pathlib import Path

import numpy as np

from adsa import config
from adsa.eda_agent import _bullets, check_insight
from adsa.ingestion import DatasetState
from adsa.llm import LLMError, extract_json
from adsa.model_agent import _clean, _r
from adsa.tools import explain as X
from adsa.tools.cleaning import ToolError

INTERPRET_PROMPT = """You are the explanation brain of a data-science agent. Below are FACTS about which features a trained model uses.
Write 3 to 5 findings for a beginner, each ONE short sentence (max 35 words).
RULES: copy every number exactly from FACTS (never invent, recompute or subtract numbers; row counts only if they appear in FACTS).
For direction, copy the sentence given in 'direction_text' and do NOT guess what a feature's numbers mean (for example a larger class number is not a "higher class"): only say that higher stored values push the prediction up or down. Name the most important features and say
whether higher values push the prediction up or down (only when 'direction' is given). Mention if the two methods disagree or a warning exists.
The model shows what it USES, not what CAUSES the outcome: never claim causes. Reply with ONE JSON object only: {"insights": ["...", "..."]}"""


@contextlib.contextmanager
def _bigger_answers():
    old = config.LLM_MAX_TOKENS
    config.LLM_MAX_TOKENS = max(old, config.EXPLAIN_LLM_MAX_TOKENS)
    try:
        yield
    finally:
        config.LLM_MAX_TOKENS = old


def agreement(shap_order: list, perm: "pd.Series") -> dict:
    """Do the two methods name the same most-important features?"""
    k = min(3, len(shap_order))
    top_s = set(shap_order[:k])
    if float(perm.max()) <= 1e-9:
        return {"level": "unclear", "overlap": 0, "k": k,
                "text": "Shuffling single features did not lower the final-exam score, so the cross-check cannot confirm the ranking."}
    top_p = set(perm.index[:k])
    o = len(top_s & top_p)
    level = "agree" if o == k or o >= 2 else ("partly" if o == 1 else "disagree")
    text = {"agree": f"Both methods name mostly the same top {k} features, so the ranking is consistent.",
            "partly": f"The two methods share only 1 of the top {k} features, so treat the ranking with care.",
            "disagree": f"The two methods name different top {k} features, so do not trust the ranking."}[level]
    return {"level": level, "overlap": o, "k": k, "text": text}


def rule_insights(summary, problem, bundle, agree, method, warnings_) -> list:
    pos = (bundle["labels"] or {}).get(1, "1")
    out = []
    top = summary[:3]
    names = ", ".join(f"'{d['name']}'" for d in top)
    out.append(f"The model relies most on {names}; these have the largest average impact on its predictions.")
    for d in top[:2]:
        if d["direction"] in ("up", "down"):
            what = f"the predicted probability of '{pos}'" if problem == "classification" else f"the predicted {bundle['target']}"
            word = "raise" if d["direction"] == "up" else "lower"
            out.append(f"Higher values of '{d['name']}' tend to {word} {what} (about {d['share_pct']}% of the total impact).")
        elif d["direction"] == "mixed":
            out.append(f"'{d['name']}' matters ({d['share_pct']}% of the total impact), but its effect is not a simple 'higher is more / less'.")
    out.append(agree["text"])
    if method.startswith("SHAP") is False:
        out.append("SHAP could not be used, so only the shuffle-a-feature method was used (no direction information).")
    out.append("These explanations show what the model uses, not what causes the outcome in real life.")
    return out


def run_explaining(state: DatasetState, llm=None, model_dir="outputs/model", out_dir="outputs/explain", verbose=True) -> dict:
    say = print if verbose else (lambda *a, **k: None)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = X.load_bundle(Path(model_dir) / "best_model.joblib")
    bundle.setdefault("target", state.target)
    problem, feats = bundle["problem"], bundle["features"]
    nc = X.data_view(bundle)["n_classes"]
    last = type(bundle["model"].steps[-1][1]).__name__
    if last.startswith("Dummy"):
        raise ToolError("The chosen model is a naive baseline that ignores all features, so there is nothing to explain.")
    state.record("explain_start", f"Explaining {bundle['name']} on {len(bundle['X_test'])} test rows, {len(feats)} features.")
    warnings_, charts = [], []

    # ---- two methods
    shap_res, shap_note = None, ""
    try:
        shap_res = X.compute_shap(bundle)
        state.record("shap", f"{shap_res['method']} on {shap_res['n_explained']} test rows.")
    except ToolError as e:
        shap_note = str(e)
        warnings_.append(f"SHAP was not used: {shap_note} Only permutation importance is shown.")
        state.record("shap_failed", shap_note)
    perm = X.permutation_scores(bundle)
    say(f"  permutation importance done; SHAP: {'ok (' + shap_res['method'] + ')' if shap_res else 'not used'}")

    # ---- summaries
    if shap_res:
        sv, rows = shap_res["values"], shap_res["rows"]
        summary = X.feature_summary(sv, rows, feats, problem, nc)
        method = shap_res["method"]
        order = [d["name"] for d in summary]
        imp_rows = [{"name": d["name"], "value": d["mean_abs_impact"],
                     "label": X.impact_text(d["mean_abs_impact"], problem)} for d in summary]
    else:
        sv, rows, method = None, None, "Permutation importance"
        tot = float(perm.sum()) or 1.0
        summary = [{"name": f, "mean_abs_impact": float(v), "share_pct": round(100 * float(v) / tot, 1), "direction": None, "detail": {}}
                   for f, v in perm.items()]
        order = [d["name"] for d in summary]
        imp_rows = [{"name": d["name"], "value": d["mean_abs_impact"], "label": f"{d['mean_abs_impact']:.3f}"} for d in summary]
    agree = agreement(order, perm)
    if agree["level"] in ("disagree", "unclear", "partly"):
        warnings_.append(agree["text"])
    if summary and summary[0]["share_pct"] > config.EXPLAIN_DOMINANT_SHARE and len(feats) > 1:
        warnings_.append(f"One feature, '{summary[0]['name']}', carries {summary[0]['share_pct']}% of the total impact. "
                         "Check that it is not a leak (a column that already reveals the answer).")
    if shap_res and shap_res["n_explained"] < len(bundle["X_test"]):
        warnings_.append(f"SHAP explained a random sample of {shap_res['n_explained']} of {len(bundle['X_test'])} test rows to stay fast.")
    if len(bundle["X_test"]) < 50:
        warnings_.append("The test set is small, so the importance numbers are rough.")

    # ---- charts
    try:
        charts.append({"file": X.chart_importance(imp_rows, method, bundle, out_dir), "title": "Feature importance",
                       "caption": "Longer bar = the model relies on that feature more." if shap_res else
                                  "Longer bar = the score drops more when that feature is shuffled."})
        if shap_res and sv.ndim == 2:
            charts.append({"file": X.chart_beeswarm(sv, rows, summary, bundle, out_dir), "title": "Direction of impact",
                           "caption": "Each dot is one test row. Dots on the right push the prediction up; darker dots are higher feature values."})
    except Exception as e:
        warnings_.append(f"A chart could not be drawn: {type(e).__name__}: {str(e)[:100]}")
    cases = []
    if shap_res and sv.ndim == 2:
        try:
            base = float(np.mean(_pred(bundle, bundle["X_train"][feats].sample(min(config.EXPLAIN_BACKGROUND, len(bundle["X_train"])), random_state=config.MODEL_SEED))))
            cases = X.local_cases(sv, rows, bundle, base)
            for i, c in enumerate(cases):
                c["file"] = X.chart_local(c, i + 1, bundle, out_dir)
                charts.append({"file": c["file"], "title": f"One case: {c['label']}",
                               "caption": "Red bars raised this prediction, blue bars lowered it."})
        except Exception as e:
            warnings_.append(f"The single-case chart could not be drawn: {type(e).__name__}: {str(e)[:100]}")

    # ---- findings
    facts = _facts(state, bundle, summary, perm, agree, method, warnings_)
    facts["rows_explained"] = shap_res["n_explained"] if shap_res else 0
    insights = [{"text": t, "source": "rules", "verified": True, "unmatched": []}
                for t in rule_insights(summary, problem, bundle, agree, method, warnings_)]
    note, mode = "", "rules"
    if llm is not None:
        mode = "llm"
        try:
            with _bigger_answers():
                text = llm.chat([{"role": "system", "content": INTERPRET_PROMPT},
                                 {"role": "user", "content": "FACTS:\n" + json.dumps(facts, separators=(",", ":"), default=str)}])
            try:
                d = extract_json(text)
                ai = d.get("insights") if isinstance(d, dict) else None
                ai = [str(i).strip() for i in ai if str(i).strip()][:5] if isinstance(ai, list) else []
            except ValueError:
                ai = _bullets(text)
            if not ai:
                note = "the model returned no findings"
            insights = [{"text": t, "source": "llm", **check_insight(t, facts)} for t in ai] + insights
        except LLMError as e:
            note = f"AI findings request failed: {e}"
        if note:
            say(f"  [!] No AI findings: {note}")
            state.record("ai_findings_missing", note)

    res = {"mode": mode, "method": method, "model": bundle["name"], "problem": problem, "target": bundle["target"],
           "n_explained": shap_res["n_explained"] if shap_res else 0, "features": summary,
           "permutation": {k: _r(v, 4) for k, v in perm.items()}, "agreement": agree, "cases": _clean(cases),
           "warnings": warnings_, "insights": insights, "insights_note": note, "charts": charts, "out_dir": str(out_dir)}
    res = _clean(res)
    (out_dir / "explain_report.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    (out_dir / "explain_report.html").write_text(render_html(state, res), encoding="utf-8")
    state.record("explain_done", f"Top feature: {summary[0]['name']} ({summary[0]['share_pct']}%). Methods agree: {agree['level']}.")
    return res


def _pred(bundle, A):
    est = bundle["model"]
    if bundle["problem"] == "classification" and X.data_view(bundle)["n_classes"] == 2:
        return est.predict_proba(A)[:, 1]
    return est.predict(A)


def _facts(state, bundle, summary, perm, agree, method, warnings_) -> dict:
    prob = bundle["problem"] == "classification"
    top = []
    for d in summary[:6]:
        t = {"name": d["name"], "share_pct": d["share_pct"], "direction": d["direction"]}
        if d["direction"] in ("up", "down"):
            what = f"the predicted probability of '{(bundle['labels'] or {}).get(1, '1')}'" if prob else f"the predicted {bundle['target']}"
            t["direction_text"] = f"higher stored values of '{d['name']}' {'raise' if d['direction'] == 'up' else 'lower'} {what}"
        elif d["direction"] == "mixed":
            t["direction_text"] = f"'{d['name']}' has no simple 'higher is more or less' effect"
        t["impact"] = round(100 * d["mean_abs_impact"], 1) if prob and method.startswith("SHAP") else round(d["mean_abs_impact"], 3)
        top.append(t)
    return {"goal": state.goal, "target": bundle["target"], "problem_type": bundle["problem"], "model": bundle["name"], "method": method,
            "impact_unit": "percentage points of predicted probability" if prob and method.startswith("SHAP") else "target units",
            "positive_class": (bundle["labels"] or {}).get(1), "test_rows": int(len(bundle["X_test"])), "top_features": top,
            "permutation_score_drop": {k: _r(v, 3) for k, v in list(perm.items())[:5]},
            "methods_agree": agree["level"], "warnings": [w[:160] for w in warnings_[:4]]}


def render_html(state, res) -> str:
    e = html.escape
    li = lambda i: f"<li>{e(i['text'])}" + ("" if i["verified"] else f' <span class="warn">unverified: {e(", ".join(i["unmatched"]))}</span>') + "</li>"
    ai = "".join(li(i) for i in res["insights"] if i["source"] == "llm")
    comp = "".join(li(i) for i in res["insights"] if i["source"] == "rules")
    warns = "".join(f"<li>{e(x)}</li>" for x in res["warnings"])
    cards = "".join(f'<figure><img src="{e(Path(c["file"]).name)}" alt="{e(c["title"])}"><figcaption><b>{e(c["title"])}.</b> {e(c["caption"])}</figcaption></figure>' for c in res["charts"])
    rows = "".join(f"<tr><td>{e(f['name'])}</td><td>{f['share_pct']}%</td><td>{e(str(f['direction'] or '-'))}</td><td>{res['permutation'].get(f['name'], 0)}</td></tr>" for f in res["features"])
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ADSA explanation report</title><style>
:root{{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--line:#e7e6e2;--warn:#b45309}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--line:#383835;--warn:#fbbf24}}}}
body{{background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif;margin:0 auto;max-width:960px;padding:24px 16px}}
h1{{font-size:1.5rem;margin:0 0 4px}}h2{{font-size:1.1rem;margin-top:28px}}p.meta{{color:var(--ink2);margin:0}}li{{margin:6px 0}}.warn{{color:var(--warn);font-size:.85em}}
table{{border-collapse:collapse;width:100%;font-size:.9rem}}td,th{{border-bottom:1px solid var(--line);padding:6px 10px;text-align:left}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:20px}}
figure{{margin:0;border:1px solid var(--line);border-radius:8px;padding:10px}}img{{width:100%;height:auto;border-radius:4px;background:#fcfcfb}}figcaption{{color:var(--ink2);font-size:.9rem;margin-top:8px}}
</style></head><body><h1>Why the model predicts what it does: {e(state.source_name)}</h1>
<p class="meta">Model: {e(res['model'])} &middot; method: {e(res['method'])} &middot; rows explained: {res['n_explained']}</p>
<h2>Findings</h2><ul>{comp}</ul>{'<h2>AI interpretation</h2><ul>' + ai + '</ul>' if ai else ''}
{'<h2>Warnings</h2><ul>' + warns + '</ul>' if warns else ''}
<h2>Features</h2><table><tr><th>Feature</th><th>Share of impact</th><th>Higher value</th><th>Score drop when shuffled</th></tr>{rows}</table>
<h2>Charts</h2><div class="grid">{cards}</div></body></html>"""
