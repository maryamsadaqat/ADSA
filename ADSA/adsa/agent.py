"""The LLM-driven agent loop (Step 3).

    OBSERVE : inspect the data, build a SHORT summary (the model never sees the raw table)
    REASON  : ask the language model what to do next; it answers with JSON
    ACT     : run each chosen tool through run_tool(), which refuses unsafe or invalid requests
    OBSERVE : look again, tell the model what happened, repeat

Safety net: if the model is unreachable, answers badly twice, or runs out of rounds before the data is
model-ready, the rule-based planner from Step 2 finishes the job. The agent therefore always ends.
"""
import json

from adsa import config
from adsa.ingestion import DatasetState
from adsa.llm import LLMError, extract_json
from adsa.planner import clean_dataset, final_notes, make_plan
from adsa.tools.cleaning import check_model_ready
from adsa.tools.inspection import inspect_dataset
from adsa.tools.registry import run_tool, tool_menu

SYSTEM_PROMPT = """You are the decision-making brain of an autonomous data-science agent.
Your job in this phase: prepare a dataset so that a machine-learning model can be trained on it.
You do not see the raw table. You see a summary report, a menu of tools, and the history of what was already done.

RULES
1. Reply with ONE JSON object and nothing else (no prose before or after it).
2. Only use tools from the menu, with exactly the parameters listed.
3. Never drop or modify the target column, except with encode_target or drop_rows_missing_target.
4. Use the user's goal and the meaning of each column (judge it from its name and values) to decide.
5. For IMPOSSIBLE values (e.g. age 280, a score above its maximum, a negative price) use handle_invalid_values and
   give min_value / max_value that you work out from the column's meaning.
6. For outliers decide per column: clip them with handle_outliers when they are noise or errors; use keep_as_is
   when extreme values may be the real signal (e.g. transaction amounts when the goal is fraud detection).
7. Order matters: remove duplicates and useless columns first, convert dates, handle invalid values, fill missing
   values, handle outliers, and encode text columns last (encoding needs complete columns).
8. A "suggested_plan" from a simple rule engine is provided. It is a hint, not an order: you may accept,
   change or skip its items when you have a better reason, and you must add what it missed.
9. Do not repeat actions that already succeeded. If an action was REFUSED, read why and fix your request.
10. Set "done": true only when the data should be model-ready (no missing values, all columns numeric).

ANSWER FORMAT
{"reasoning": "2-4 short sentences: what you noticed and why you chose these actions",
 "actions": [{"tool": "<tool name>", "params": {<parameters>}, "why": "<short reason>"}],
 "done": false}"""


class AgentReplyError(Exception):
    """The model's JSON was valid but did not have the expected structure."""


# ---------------------------------------------------------------- OBSERVE: a compact summary for the model
def summarize_for_llm(report: dict, state: DatasetState, status: dict) -> dict:
    cols = {}
    for i, (name, c) in enumerate(report["columns"].items()):
        if i >= config.MAX_COLUMNS_IN_PROMPT:
            cols["..."] = f"{len(report['columns']) - i} more columns not shown"
            break
        d = {"kind": c["kind"], "missing_pct": c["missing_pct"], "unique": c["unique"]}
        if c["kind"] in ("numeric", "numeric_id"):
            d.update({"min": c["min"], "max": c["max"], "mean": c["mean"]})
            if c.get("outlier_pct"):
                d["outlier_pct"] = c["outlier_pct"]
            if c.get("extreme_count"):
                d["extreme_count"] = c["extreme_count"]
            if c.get("invalid_count"):
                d["impossible_by_name_rule"] = c["invalid_count"]
        elif c["kind"] == "categorical" and c["unique"] <= config.ONEHOT_MAX_UNIQUE:
            # example values only for category-like columns; for names, emails, IDs... nothing is shown
            d["top_values"] = dict(list(c.get("top_values", {}).items())[:3])
        cols[name] = d
    summary = {
        "rows": report["shape"]["rows"], "columns": cols, "issues": report["issues"],
        "duplicate_rows": report.get("duplicate_rows", 0),
        "kept_outliers_on_purpose": sorted(state.protected),
        "model_ready": status["ready"], "still_wrong": status["problems"][:10],
    }
    if "target" in report:
        t = report["target"]
        summary["target"] = {k: v for k, v in t.items() if k in
                             ("name", "problem_type", "class_counts", "imbalance_ratio", "is_imbalanced")}
    return summary


def build_user_message(state, summary, suggestions, history, model_name: str = "") -> str:
    parts = [
        f"GOAL: {state.goal or '(not given)'}",
        f"TARGET COLUMN: {state.target}",
        "DATA SUMMARY:\n" + json.dumps(summary, indent=1, default=str),
        "TOOL MENU:\n" + tool_menu(),
        "SUGGESTED_PLAN (hint from rule engine):\n" + json.dumps(
            [{"tool": a["tool"], "params": a["params"], "why": a["why"]} for a in suggestions], default=str),
        "HISTORY OF ACTIONS SO FAR:\n" + (json.dumps(history[-20:], indent=1, default=str) if history else "(none yet)"),
        "Reply with the JSON object only.",
    ]
    if not config.LLM_THINKING and "qwen" in str(model_name).lower():   # Qwen3 switch; other models do not need it
        parts.append("/no_think")
    return "\n\n".join(parts)


# ---------------------------------------------------------------- REASON: ask the model, validate the answer
def parse_decision(text: str) -> dict:
    data = extract_json(text)                       # ValueError if no JSON
    actions = data.get("actions")
    if actions is None and "action" in data:        # tolerate a single "action"
        actions = [data["action"]]
    if actions is None:
        actions = []
    if not isinstance(actions, list):
        raise AgentReplyError("'actions' must be a list")
    clean = []
    for a in actions[:config.LLM_MAX_ACTIONS_PER_ROUND]:
        if not isinstance(a, dict) or not isinstance(a.get("tool"), str):
            raise AgentReplyError(f"each action needs a 'tool' name, got: {a!r}")
        params = a.get("params") or {}
        if not isinstance(params, dict):
            raise AgentReplyError(f"'params' must be an object, got: {params!r}")
        clean.append({"tool": a["tool"], "params": params, "why": str(a.get("why", ""))})
    return {"reasoning": str(data.get("reasoning", "")), "actions": clean, "done": bool(data.get("done", False))}


def ask_model(llm, messages) -> dict:
    """One model call, with retries when the answer is not usable JSON. Raises LLMError if it never is."""
    last_problem = ""
    for attempt in range(1 + config.LLM_RETRIES):
        msgs = list(messages)
        if last_problem:
            msgs.append({"role": "user", "content": f"Your previous answer was unusable ({last_problem}). "
                                                    "Reply again with ONE valid JSON object in the required format."})
        text = llm.chat(msgs)                       # LLMError propagates (network etc.)
        try:
            return parse_decision(text)
        except (ValueError, AgentReplyError) as exc:
            last_problem = str(exc)
    raise LLMError(f"model gave no usable answer after {1 + config.LLM_RETRIES} tries ({last_problem})")


# ---------------------------------------------------------------- the loop
def run_agent(state: DatasetState, llm, max_rounds: int = None, verbose: bool = True) -> dict:
    """Run the LLM agent until the data is model-ready; use the rule-based planner if the LLM cannot finish."""
    max_rounds = max_rounds or config.LLM_MAX_ROUNDS
    history, actions_done, fallback_reason, rounds_used = [], [], None, 0
    state.record("agent_start", f"LLM agent started (model: {getattr(llm, 'model', 'custom')}).")

    for rnd in range(1, max_rounds + 1):
        report = inspect_dataset(state)
        status = check_model_ready(state)
        suggestions = make_plan(report, state)
        if status["ready"] and not suggestions:      # model-ready and nothing left that the tools could improve
            break
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_message(
                        state, summarize_for_llm(report, state, status), suggestions, history,
                        getattr(llm, "model", ""))}]
        try:
            decision = ask_model(llm, messages)
        except LLMError as exc:
            fallback_reason = str(exc)
            state.record("llm_unavailable", fallback_reason)
            if verbose:
                print(f"\n[!] LLM problem in round {rnd}: {fallback_reason}")
            break

        rounds_used = rnd
        state.record("llm_reasoning", decision["reasoning"] or "(no reasoning given)")
        if verbose:
            print(f"\n--- Round {rnd} --- LLM reasoning: {decision['reasoning']}")
        for a in decision["actions"]:
            res = run_tool(state, a["tool"], **a["params"])
            entry = {"round": rnd, "tool": a["tool"], "params": a["params"], "ok": res["ok"],
                     "result": res["message"], "why": a["why"], "source": "llm"}
            history.append({k: entry[k] for k in ("round", "tool", "params", "ok", "result")})
            actions_done.append(entry)
            if verbose:
                print(f"  [{'OK' if res['ok'] else 'REFUSED'}] {a['tool']}: {res['message']}")
        if decision["done"]:
            status = check_model_ready(state)
            if status["ready"]:
                break
            history.append({"round": rnd, "note": "You said done, but the data is NOT model-ready yet.",
                            "still_wrong": status["problems"][:10]})

    status = check_model_ready(state)
    mode = "llm"
    if not status["ready"]:
        mode = "hybrid" if rounds_used else "rules"
        if fallback_reason is None:
            fallback_reason = "LLM did not reach a model-ready dataset within the allowed rounds."
        state.record("fallback_to_rules", fallback_reason)
        if verbose:
            print("\n[fallback] Rule-based planner finishes the job.")
        result = clean_dataset(state, verbose=verbose)
        for r in result["actions"]:
            actions_done.append({"round": "fallback", "tool": r["tool"], "ok": r["ok"],
                                 "result": r["message"], "why": r["why"], "source": "rules"})
        status = result["status"]
    notes = final_notes(state)
    return {"mode": mode, "rounds": rounds_used, "actions": actions_done, "status": status,
            "notes": notes, "fallback_reason": fallback_reason}

