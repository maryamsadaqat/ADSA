"""Tool registry = the agent's MENU of actions.

The AI model (Step 3) will be shown this menu and will reply with a tool name plus
parameters. run_tool() then checks the request and executes it safely.
Keeping every tool in one dictionary means: add a tool here and the agent can use it.
"""
from adsa.ingestion import DatasetState
from adsa.tools import cleaning as c

TOOLS = {
    "drop_columns": {
        "fn": c.drop_columns,
        "description": "Remove columns that carry no useful information (ID, constant, mostly empty).",
        "params": {"columns": "list of column names", "reason": "short text"},
    },
    "drop_duplicates": {"fn": c.drop_duplicates, "description": "Remove exact duplicate rows.", "params": {}},
    "drop_rows_missing_target": {
        "fn": c.drop_rows_missing_target,
        "description": "Remove rows whose target value is empty.", "params": {},
    },
    "fill_missing": {
        "fn": c.fill_missing,
        "description": "Fill empty cells in one column.",
        "params": {"column": "name", "strategy": "auto | mean | median | mode | constant:<value>"},
    },
    "convert_datetime": {
        "fn": c.convert_datetime,
        "description": "Replace a text date column by year, month, day, day-of-week columns.",
        "params": {"column": "name"},
    },
    "handle_invalid_values": {
        "fn": c.handle_invalid_values,
        "description": "Mark IMPOSSIBLE values (e.g. age 280, negative price) as missing so they get filled. "
                       "Range comes from the column name or from min_value/max_value.",
        "params": {"column": "name", "min_value": "optional number", "max_value": "optional number"},
    },
    "handle_outliers": {
        "fn": c.handle_outliers,
        "description": "Clip extreme values of one numeric column using the IQR rule.",
        "params": {"column": "name"},
    },
    "keep_as_is": {
        "fn": c.keep_as_is,
        "description": "Deliberately do NOT clip outliers of a numeric column because extreme values may be the real "
                       "signal (e.g. transaction amounts in fraud detection). Give a reason.",
        "params": {"column": "name", "reason": "short text"},
    },
    "encode_categorical": {
        "fn": c.encode_categorical,
        "description": "Turn a text column into numbers.",
        "params": {"column": "name", "method": "auto | onehot | label"},
    },
    "encode_target": {"fn": c.encode_target, "description": "Turn a text target into 0,1,2...", "params": {}},
}


def run_tool(state: DatasetState, name: str, **params) -> dict:
    """Execute one tool safely. Never crashes the agent: errors come back as a result."""
    if name not in TOOLS:
        return {"ok": False, "tool": name, "message": f"Unknown tool '{name}'. Available: {list(TOOLS)}"}
    try:
        message = TOOLS[name]["fn"](state, **params)
        return {"ok": True, "tool": name, "message": message}
    except c.ToolError as e:
        state.record(name, f"REFUSED: {e}")
        return {"ok": False, "tool": name, "message": str(e)}
    except TypeError as e:  # wrong or missing parameters
        state.record(name, f"BAD PARAMETERS: {e}")
        return {"ok": False, "tool": name, "message": f"Bad parameters: {e}"}


def tool_menu() -> str:
    """The menu as text (this is what we will paste into the AI model's prompt in Step 3)."""
    lines = []
    for n, t in TOOLS.items():
        lines.append(f"- {n}({', '.join(f'{k}: {v}' for k, v in t['params'].items())}): {t['description']}")
    return "\n".join(lines)
