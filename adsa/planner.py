"""Rule-based planner: turns an inspection REPORT into a list of cleaning ACTIONS.

In Step 3 the AI model will take over this job (it will read the same report and the
same tool menu). We build the rule-based version first because:
  * it proves the tools work end to end,
  * it becomes the safe FALLBACK if the AI model is unreachable or answers badly.

clean_dataset() is a small version of the agent loop:
    observe (inspect) -> reason (make_plan) -> act (run_tool) -> observe again ... until ready.
"""
from adsa import config
from adsa.ingestion import DatasetState
from adsa.tools.cleaning import check_model_ready
from adsa.tools.inspection import inspect_dataset
from adsa.tools.registry import run_tool


def make_plan(report: dict, state: DatasetState) -> list:
    """Return an ordered list of {'tool', 'params', 'why'} actions for the current data."""
    plan, cols, target = [], report["columns"], state.target
    features = {n: c for n, c in cols.items() if n != target}

    def add(tool, why, **params):
        plan.append({"tool": tool, "params": params, "why": why})

    if report.get("duplicate_rows", 0) > 0:
        add("drop_duplicates", f"{report['duplicate_rows']} exact duplicate rows can bias the model.")

    if target and cols[target]["missing"] > 0:
        add("drop_rows_missing_target", "rows without a target value cannot be used for learning.")

    # columns to remove entirely
    to_drop = {}
    for n, c in features.items():
        n_rows = report["shape"]["rows"]
        if c["unique"] <= 1:
            to_drop[n] = "constant column"
        elif c["kind"] == "numeric_id":
            to_drop[n] = "row number / ID"
        elif c["kind"] == "categorical" and c["unique"] / n_rows > config.HIGH_CARDINALITY_RATIO:
            to_drop[n] = "ID-like (almost every value different)"
        elif c["missing_pct"] > config.HIGH_MISSING_PCT:
            to_drop[n] = f"{c['missing_pct']}% missing (too empty to repair)"
    for n, why in to_drop.items():
        add("drop_columns", f"'{n}': {why}.", columns=[n], reason=why)

    remaining = {n: c for n, c in features.items() if n not in to_drop}

    for n, c in remaining.items():
        if c["kind"] == "datetime_text":
            add("convert_datetime", f"'{n}' holds dates as text; extract year/month/day.", column=n)

    for n, c in remaining.items():
        if c.get("invalid_count", 0) > 0:
            add("handle_invalid_values", f"'{n}' has {c['invalid_count']} impossible value(s); they are errors, not real data.", column=n)

    for n, c in remaining.items():
        if (c["missing"] > 0 or c.get("invalid_count", 0) > 0) and c["kind"] != "datetime_text":
            why = (f"'{n}' has {c['missing_pct']}% missing values" if c["missing"] else f"'{n}': impossible values were blanked") + "."
            add("fill_missing", why, column=n, strategy="auto")

    for n, c in remaining.items():
        if n in state.protected or n in state.outliers_done:
            continue   # the agent decided on purpose to keep this column's outliers
        if c["kind"] == "numeric" and (c.get("outlier_pct", 0) >= config.OUTLIER_ACT_PCT or c.get("extreme_count", 0) > 0):
            add("handle_outliers", f"'{n}' has {c['outlier_pct']}% outliers ({c.get('extreme_count', 0)} extreme).", column=n)

    for n, c in remaining.items():
        if c["kind"] in ("categorical", "boolean"):
            add("encode_categorical", f"'{n}' is text/boolean; models need numbers.", column=n, method="auto")

    if target and cols[target]["kind"] in ("categorical", "boolean"):
        add("encode_target", "target is text; convert to numeric class labels.")
    return plan


def final_notes(state: DatasetState) -> list:
    """Honest remarks about the finished data (also written to the decision log)."""
    final = inspect_dataset(state)
    notes = []
    look_alike = int(state.df.duplicated().sum())
    if look_alike > 0 and final.get("duplicate_rows", 0) == 0:
        notes.append(f"{look_alike} rows have identical values in the remaining columns, but they were different records in the "
                     "original file (e.g. different IDs or names), so they are kept.")
    elif final.get("duplicate_rows", 0) > 0:
        notes.append(f"{final['duplicate_rows']} duplicate rows are still present.")
    if state.target and final.get("target", {}).get("is_imbalanced"):
        notes.append("Target is imbalanced. Balancing (e.g. SMOTE) is deliberately NOT done here: it must be "
                     "applied only to the training part of the data, which is created in the modelling step.")
    for n in notes:
        state.record("note", n)
    return notes


def clean_dataset(state: DatasetState, max_rounds: int = 3, verbose: bool = True) -> dict:
    """Run observe -> plan -> act rounds until the data is model-ready (or rounds run out)."""
    all_results = []
    for rnd in range(1, max_rounds + 1):
        report = inspect_dataset(state)
        plan = make_plan(report, state)
        if verbose:
            print(f"\n--- Round {rnd}: {len(plan)} action(s) planned ---")
        for a in plan:
            res = run_tool(state, a["tool"], **a["params"])
            res["why"] = a["why"]
            all_results.append(res)
            if verbose:
                print(f"  [{'OK' if res['ok'] else 'REFUSED'}] {a['tool']}: {res['message']}")
                print(f"        why: {a['why']}")
        status = check_model_ready(state)
        if status["ready"]:
            break
    notes = final_notes(state)
    return {"rounds": rnd, "actions": all_results, "status": status, "notes": notes}
