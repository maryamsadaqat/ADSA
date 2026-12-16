"""The EDA agent (Step 4): the language model LOOKS at computed facts, CHOOSES which charts to draw and
WRITES findings. Plain code draws the charts and checks the findings.

    FACTS   : compute_eda_facts() -> numbers only (the model never sees raw rows)
    REASON  : the model answers with JSON {reasoning, charts[], insights[]}
    ACT     : every chart goes through run_eda_tool(), which refuses unknown tools, bad columns, repeats
    CHECK   : every number in a model-written finding is compared with the facts; unmatched ones are
              marked "unverified" (shown, but flagged)
    SAFETY  : if the model fails or draws too little, a rule-based plan fills in. The agent always ends.
"""
import contextlib
import html
import json
import re
from pathlib import Path

from adsa import config
from adsa.agent import AgentReplyError
from adsa.ingestion import DatasetState
from adsa.llm import LLMError, extract_json
from adsa.tools.eda import (EDA_TOOLS, compute_eda_facts, eda_menu, public_facts, run_eda_tool, SERIES)

MIN_CHARTS = 4          # if the model draws fewer useful charts than this, the rule-based plan tops up
MAX_INSIGHTS = 6

SYSTEM_PROMPT = """You are the analysis brain of an autonomous data-science agent. The data is already cleaned.
Your job now: explore it. You do not see the raw table. You see computed FACTS and a menu of chart tools.

RULES
1. Reply with ONE JSON object and nothing else.
2. Choose between 4 and %(max_charts)d charts from the menu. Always include target_distribution and feature_ranking.
   Use feature_vs_target for the strongest features, feature_distribution for lopsided (skewed) ones, and
   correlation_heatmap when features may be redundant. Use only column names that appear in FACTS.
3. Write 3 to %(max_insights)d findings. Each is ONE short sentence (max 30 words) for a beginner.
4. Every number in a finding MUST be copied from FACTS. Never invent or recompute numbers. If a fact is missing, say nothing about it.
5. Findings should say what matters for the next step (modelling): class balance, strongest features, redundant
   features, lopsided features, weak signal.
6. Class balance: copy the word in FACTS 'class_balance' ("imbalanced" or "fairly balanced"); do not decide this yourself.
7. Do not claim causes. Say "is associated with", not "causes".

ANSWER FORMAT
{"reasoning": "1-3 short sentences: what you noticed and why you chose these charts",
 "charts": [{"tool": "<name>", "params": {<parameters>}, "why": "<short reason>"}],
 "insights": ["<finding 1>", "<finding 2>"]}""" % {"max_charts": config.EDA_MAX_CHARTS, "max_insights": MAX_INSIGHTS}


# ------------------------------------------------------------------ rule-based parts (fallback + always-on facts)
def default_plan(facts: dict) -> list:
    """The charts a careful analyst would draw first. No AI needed."""
    plan = []
    if facts.get("problem_type"):
        plan.append({"tool": "target_distribution", "params": {}, "why": "see the class balance / target spread"})
        plan.append({"tool": "feature_ranking", "params": {}, "why": "which features tell most about the target"})
    if facts["features"] >= 3:
        plan.append({"tool": "correlation_heatmap", "params": {}, "why": "spot redundant features"})
    ranked = facts.get("_ranked", [])
    if facts.get("problem_type"):
        for c in ranked[:3]:
            plan.append({"tool": "feature_vs_target", "params": {"column": c}, "why": "strong feature: how it differs by target"})
    skewed = facts.get("skewed_features") or []
    if skewed:
        plan.append({"tool": "feature_distribution", "params": {"column": skewed[0]["name"]}, "why": "most lopsided feature"})
    elif ranked:
        plan.append({"tool": "feature_distribution", "params": {"column": ranked[0]}, "why": "shape of the strongest feature"})
    return plan[:config.EDA_MAX_CHARTS]


def strongest_distinct(facts: dict, n: int) -> list:
    """The n strongest features, skipping near-copies of one already chosen (e.g. Sex_male and Sex_female)."""
    pairs = facts.get("redundant_pairs", [])
    chosen = []
    for c in facts.get("_ranked", []):
        if any((p["a"] == c and p["b"] in chosen) or (p["b"] == c and p["a"] in chosen) for p in pairs):
            continue
        chosen.append(c)
        if len(chosen) == n:
            break
    return chosen


def ensure_top_charts(charts: list, facts: dict) -> list:
    """The AI may skip the most important features. Make sure they get a feature-vs-target chart, and drop
    distribution charts of weak features first if the chart limit is reached."""
    if not facts.get("problem_type"):
        return charts
    for c in charts:                                      # tools without parameters: ignore harmless extras the AI added
        if c["tool"] in ("target_distribution", "feature_ranking", "correlation_heatmap"):
            c["params"] = {}
    top = strongest_distinct(facts, config.EDA_MIN_TOP_CHARTS)
    have = {c["params"].get("column") for c in charts if c["tool"] == "feature_vs_target"}
    out = list(charts)
    for col in reversed(top):
        if col not in have:
            out.insert(0, {"tool": "feature_vs_target", "params": {"column": col}, "why": "one of the strongest features: how it differs by target (added by rules)", "source": "rules"})
    strong = set(facts.get("_ranked", [])[:3])
    while len(out) > config.EDA_MAX_CHARTS:
        weak = [i for i, c in enumerate(out) if c["tool"] == "feature_distribution" and c["params"].get("column") not in strong]
        out.pop(weak[-1] if weak else len(out) - 1)
    return out


def rule_insights(facts: dict) -> list:
    """Findings written by plain code from the facts. Always correct, a bit plain."""
    out = []
    if facts.get("classes"):
        parts = ", ".join(f"{k}: {v['pct']}%" for k, v in facts["classes"].items())
        sentence = f"Target '{facts['target']}' classes: {parts}."
        if facts.get("imbalance_ratio", 1) > config.IMBALANCE_RATIO:
            sentence += f" The classes are imbalanced (ratio {facts['imbalance_ratio']} : 1), so accuracy alone will mislead; use precision/recall."
        else:
            sentence += f" The classes are fairly balanced (ratio {facts['imbalance_ratio']} : 1)."
        out.append(sentence)
    elif facts.get("target_stats"):
        s = facts["target_stats"]
        out.append(f"Target '{facts['target']}' has median {s['median']}, mean {s['mean']}, range {s['min']} to {s['max']} (skewness {s['skew']}).")
    top = facts.get("top_features") or []
    if top:
        metric = "mutual information" if facts["strength_metric"] == "mutual_info" else "absolute correlation"
        names = ", ".join(f"{f['name']} ({f['mutual_info'] if facts['strength_metric'] == 'mutual_info' else abs(f['corr_with_target'] or 0)})" for f in top[:3])
        out.append(f"Strongest features by {metric}: {names}.")
        best = top[0]["name"]
        tv = (facts.get("typical_value_by_class") or {}).get(best)
        if tv:
            out.append(f"Typical value of '{best}' per class ({facts.get('typical_value_note', '')}): " +
                       ", ".join(f"{k} = {v}" for k, v in tv.items()) + ".")
        if facts["strength_metric"] == "mutual_info" and top[0]["mutual_info"] is not None and top[0]["mutual_info"] < 0.01:
            out.append("No single feature stands out strongly; expect only modest model accuracy.")
    for p in facts.get("redundant_pairs", [])[:3]:
        out.append(f"'{p['a']}' and '{p['b']}' are almost the same information (|r| = {p['abs_corr']}); one of them may be dropped.")
    if facts.get("skewed_features"):
        s = facts["skewed_features"][0]
        out.append(f"'{s['name']}' is lopsided (skewness {s['skew']}); tree models cope, linear models may need a transform.")
    return out


# ------------------------------------------------------------------ grounding check
def _all_numbers(obj, acc):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        acc.append(float(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _all_numbers(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _all_numbers(v, acc)


_NUM = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e-?\d+)?(?:\s?%)?(?![\w])", re.I)


def check_insight(text: str, facts: dict) -> dict:
    """Is every number in the sentence found in the facts? Returns {'verified': bool, 'unmatched': [...]}."""
    pub = public_facts(facts)
    pool = []
    _all_numbers(pub, pool)
    names = list(pub.get("classes", {})) + [f["name"] for f in pub.get("top_features", [])] + \
            [str(pub.get("target", ""))] + list(pub.get("skipped_non_numeric", []))
    cleaned = text
    for n in sorted({n for n in names if n and not re.fullmatch(r"-?\d+(\.\d+)?", n)}, key=len, reverse=True):      # numbers inside names are not claims
        cleaned = cleaned.replace(n, " ")
    unmatched = []
    for m in _NUM.findall(cleaned):
        pct = m.endswith("%")
        try:
            v = float(m.rstrip("% ").replace(",", ""))
        except ValueError:
            continue
        if not pct and v == int(v) and abs(v) <= 10:      # "top 3", "2 features": counting words, not data claims
            continue
        if v == 0.5 and re.search(r"random|chance|no skill|coin|guess", text, re.I):   # 0.5 as the "no skill" reference level
            continue
        ok = any(abs(v - p) <= max(0.012 * abs(p), 0.0051) or abs(v - round(p)) < 1e-9
                 or (pct and 0 < abs(p) < 1 and abs(v - 100 * p) <= max(0.012 * abs(100 * p), 0.051)) for p in pool)
        if not ok:
            unmatched.append(m)
    return {"verified": not unmatched, "unmatched": unmatched}


# ------------------------------------------------------------------ REASON
def build_user_message(state: DatasetState, facts: dict) -> str:
    return ("GOAL: " + (state.goal or "(none given)") + "\n\nCHART MENU:\n" + eda_menu() +
            "\n\nFACTS (the only numbers you may quote):\n" + json.dumps(public_facts(facts), default=str, separators=(",", ":")) +
            "\n\nReply with the JSON object now.")


def parse_eda_decision(text: str) -> dict:
    data = extract_json(text)
    charts = data.get("charts") or []
    if not isinstance(charts, list):
        raise AgentReplyError("'charts' must be a list")
    clean = []
    for c in charts[:config.EDA_MAX_CHARTS + 2]:
        if not isinstance(c, dict) or not isinstance(c.get("tool"), str):
            raise AgentReplyError(f"each chart needs a 'tool' name, got: {c!r}")
        params = c.get("params") or {}
        if not isinstance(params, dict):
            raise AgentReplyError(f"'params' must be an object, got: {params!r}")
        clean.append({"tool": c["tool"], "params": params, "why": str(c.get("why", ""))})
    ins = data.get("insights") or []
    if not isinstance(ins, list):
        raise AgentReplyError("'insights' must be a list")
    return {"reasoning": str(data.get("reasoning", "")), "charts": clean,
            "insights": [str(i).strip() for i in ins if str(i).strip()][:MAX_INSIGHTS]}


def ask_model(llm, messages) -> dict:
    last = ""
    for _ in range(1 + config.LLM_RETRIES):
        msgs = list(messages)
        if last:
            msgs.append({"role": "user", "content": f"Your previous answer was unusable ({last}). Reply again with ONE valid JSON object."})
        text = llm.chat(msgs)
        try:
            return parse_eda_decision(text)
        except (ValueError, AgentReplyError) as exc:
            last = str(exc)
    raise LLMError(f"model gave no usable answer after {1 + config.LLM_RETRIES} tries ({last})")


INSIGHT_PROMPT = """You are the analysis brain of a data-science agent. Below are computed FACTS about a cleaned dataset.
Write 3 to %(n)d findings for a beginner, each ONE short sentence (max 30 words), useful for the modelling step
(class balance, strongest features, redundant or lopsided features, weak signal).
Every number must be copied from FACTS; never invent numbers. Say "is associated with", never "causes".
Reply with ONE JSON object only: {"insights": ["...", "..."]}""" % {"n": MAX_INSIGHTS}


@contextlib.contextmanager
def _bigger_answers():
    """Reasoning models think before they answer; give EDA requests a bigger answer budget, then restore it."""
    old = config.LLM_MAX_TOKENS
    config.LLM_MAX_TOKENS = max(old, config.EDA_LLM_MAX_TOKENS)
    try:
        yield
    finally:
        config.LLM_MAX_TOKENS = old


def _bullets(text: str) -> list:
    """If the model answered in plain bullet points instead of JSON, use those lines."""
    out = []
    for line in str(text).splitlines():
        m = re.match(r"\s*(?:[-*\u2022]|\d+[.)])\s+(.{15,300})$", line)
        if m:
            out.append(m.group(1).strip())
    return out[:MAX_INSIGHTS]


def ask_insights(llm, state: DatasetState, facts: dict) -> list:
    """Second, small request used when the first answer had charts but no findings."""
    msgs = [{"role": "system", "content": INSIGHT_PROMPT},
            {"role": "user", "content": "GOAL: " + (state.goal or "(none)") + "\n\nFACTS:\n" +
             json.dumps(public_facts(facts), default=str, separators=(",", ":"))}]
    with _bigger_answers():
        text = llm.chat(msgs)
    try:
        data = extract_json(text)
    except ValueError:
        bullets = _bullets(text)
        if bullets:
            return bullets
        snippet = " ".join(str(text).split())[:120] or "(empty answer)"
        raise ValueError(f"no valid JSON in the answer; it began: {snippet}")
    ins = data.get("insights") if isinstance(data, dict) else None
    if not isinstance(ins, list):
        return []
    return [str(i).strip() for i in ins if str(i).strip()][:MAX_INSIGHTS]


# ------------------------------------------------------------------ the run
def run_eda(state: DatasetState, llm=None, out_dir="outputs/eda", verbose=True) -> dict:
    out_dir = Path(out_dir)
    facts = compute_eda_facts(state)
    drawn, log, insights, reasoning, fallback_reason = [], [], [], "", None
    insights_note = ""
    mode = "rules"
    state.record("eda_start", f"EDA started on {facts['rows']} rows, {facts['features']} features.")

    def act(plan, source):
        for c in plan:
            res = run_eda_tool(state, out_dir, c["tool"], facts=facts, drawn=drawn, **c["params"])
            entry = {"tool": c["tool"], "params": c["params"], "why": c.get("why", ""), "ok": res["ok"],
                     "message": res["message"], "source": c.get("source", source)}
            if res["ok"]:
                entry.update({k: res[k] for k in ("file", "title", "caption")})
            log.append(entry)
            state.record(c["tool"], res["message"])
            if verbose:
                print(f"  [{'OK' if res['ok'] else 'REFUSED'}] {c['tool']} {c['params'] or ''}: {res['message']}")

    if llm is not None and facts.get("problem_type"):
        try:
            with _bigger_answers():
                decision = ask_model(llm, [{"role": "system", "content": SYSTEM_PROMPT},
                                           {"role": "user", "content": build_user_message(state, facts)}])
            reasoning = decision["reasoning"]
            state.record("llm_reasoning", reasoning or "(no reasoning given)")
            if verbose:
                print(f"\nLLM reasoning: {reasoning}")
            act(ensure_top_charts(decision["charts"], facts), "llm")
            mode = "llm"
            ai_texts = decision["insights"]
            if not ai_texts:                                  # charts but no findings: ask once, for findings only
                try:
                    ai_texts = ask_insights(llm, state, facts)
                    if not ai_texts:
                        insights_note = "the model returned no findings, even when asked again"
                except (LLMError, ValueError) as exc:
                    ai_texts, insights_note = [], f"follow-up request failed: {exc}"
                if insights_note:
                    state.record("ai_findings_missing", insights_note)
                    if verbose:
                        print(f"  [!] No AI findings: {insights_note}")
            for text in ai_texts:
                chk = check_insight(text, facts)
                insights.append({"text": text, "source": "llm", **chk})
        except LLMError as exc:
            fallback_reason = str(exc)
            state.record("llm_unavailable", fallback_reason)
            if verbose:
                print(f"\n[!] LLM problem: {fallback_reason}")
    elif llm is not None:
        fallback_reason = "No target column, so the model has nothing to rank against; rule-based plan used."
    else:
        fallback_reason = "LLM not used"

    ok_count = sum(1 for e in log if e["ok"] and (e["source"] == "llm" or mode != "llm"))   # charts the AI itself got right
    if ok_count < MIN_CHARTS:                                # safety net: rules top up
        if mode == "llm":
            mode = "hybrid"
            fallback_reason = fallback_reason or f"model drew only {ok_count} usable chart(s); rule-based plan added more."
        if verbose:
            print("\n[fallback] Rule-based plan adds charts.")
        done = {(e["tool"], json.dumps(e["params"], sort_keys=True)) for e in log if e["ok"]}
        act([c for c in default_plan(facts) if (c["tool"], json.dumps(c["params"], sort_keys=True)) not in done], "rules")
        ok_count = sum(1 for e in log if e["ok"])

    for text in rule_insights(facts):                        # computed findings are always included
        insights.append({"text": text, "source": "rules", "verified": True, "unmatched": []})

    result = {"mode": mode, "fallback_reason": fallback_reason, "reasoning": reasoning, "facts": public_facts(facts),
              "charts": [e for e in log if e["ok"]], "refused": [e for e in log if not e["ok"]], "insights": insights,
              "out_dir": str(out_dir)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eda_report.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    (out_dir / "eda_report.html").write_text(render_html(state, result), encoding="utf-8")
    state.record("eda_done", f"{ok_count} chart(s), {len(insights)} finding(s), mode {mode}.")
    return result


# ------------------------------------------------------------------ HTML gallery
def render_html(state: DatasetState, result: dict) -> str:
    e = html.escape
    cards = "".join(
        f'<figure><img src="{e(c["file"])}" alt="{e(c["title"])}"><figcaption><b>{e(c["title"])}.</b> {e(c["caption"])}'
        f'<span class="why">{e(c["why"])}</span></figcaption></figure>' for c in result["charts"])
    def li(i):
        tag = "" if i["verified"] else ' <span class="warn">unverified: ' + e(", ".join(i["unmatched"])) + "</span>"
        return f"<li>{e(i['text'])}{tag}</li>"
    ai = "".join(li(i) for i in result["insights"] if i["source"] == "llm")
    comp = "".join(li(i) for i in result["insights"] if i["source"] == "rules")
    mode = {"llm": "AI chose the charts", "hybrid": "AI + rule-based top-up", "rules": "rule-based plan"}[result["mode"]]
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ADSA EDA report</title><style>
:root{{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--line:#e7e6e2;--warn:#b45309}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--line:#383835;--warn:#fbbf24}}}}
body{{background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif;margin:0 auto;max-width:960px;padding:24px 16px}}
h1{{font-size:1.5rem;margin:0 0 4px}}h2{{font-size:1.1rem;margin-top:28px}}p.meta{{color:var(--ink2);margin:0}}
ul{{padding-left:20px}}li{{margin:6px 0}}.warn{{color:var(--warn);font-size:.85em}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:20px}}
figure{{margin:0;border:1px solid var(--line);border-radius:8px;padding:10px}}
img{{width:100%;height:auto;border-radius:4px;background:#fcfcfb}}
figcaption{{color:var(--ink2);font-size:.9rem;margin-top:8px}}.why{{display:block;font-size:.8rem;margin-top:4px;opacity:.85}}
</style></head><body>
<h1>Exploratory analysis: {e(state.source_name)}</h1>
<p class="meta">Goal: {e(state.goal or '-')} &middot; target: {e(str(state.target))} &middot; {result['facts']['rows']} rows &middot; mode: {e(mode)}</p>
<h2>Findings computed from the data</h2><ul>{comp}</ul>
{'<h2>AI interpretation</h2><ul>' + ai + '</ul>' if ai else ''}
<h2>Charts</h2><div class="grid">{cards}</div></body></html>"""
