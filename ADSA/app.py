"""ADSA - Autonomous Data Science Agent: Streamlit interface (Step 7).

Run:  streamlit run app.py
Upload a CSV/Excel file, choose the column to predict, press the button. The agent cleans the data, draws charts,
compares models, explains the winner and writes a final report. No code needed.
"""
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from adsa import config
from adsa.pipeline import STAGES, run_pipeline
from adsa.report import recommendation

st.set_page_config(page_title="ADSA - Data Science Agent", page_icon="📊", layout="wide")


def read_preview(path: Path):
    """Return (dataframe or None, error text)."""
    try:
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path, na_values=config.MISSING_PLACEHOLDERS), ""
        if path.suffix.lower() in (".xlsx", ".xls"):
            return pd.read_excel(path, na_values=config.MISSING_PLACEHOLDERS), ""
        return None, "Please upload a CSV or Excel file."
    except Exception as e:
        return None, f"Could not read the file: {str(e)[:150]}"


def show_insights(items):
    for i in items:
        tag = "🤖 " if i["source"] == "llm" else ""
        note = "" if i["verified"] else f"  \n:orange[unverified numbers: {', '.join(i['unmatched'])}]"
        st.markdown(f"- {tag}{i['text']}{note}")


def show_charts(base: Path, charts, cols=2):
    charts = [c for c in charts if (base / Path(c["file"]).name).exists()]
    for k in range(0, len(charts), cols):
        row = st.columns(cols)
        for col, c in zip(row, charts[k:k + cols]):
            with col:
                st.image(str(base / Path(c["file"]).name), caption=f"{c['title']}. {c.get('caption', '')}")


st.title("📊 ADSA: Autonomous Data Science Agent")
st.caption("Upload a dataset, say what you want to predict, and the agent does the rest: cleaning, charts, model comparison, explanation and a final report.")

# ------------------------------------------------------------------ input
with st.sidebar:
    st.header("1. Your data")
    up = st.file_uploader("CSV or Excel file", type=["csv", "xlsx", "xls"])
    df_prev, err, tmp_path = None, "", None
    if up is not None:
        if up.size > config.MAX_FILE_MB * 1024 * 1024:
            err = f"File is larger than {config.MAX_FILE_MB} MB."
        else:
            d = Path(tempfile.mkdtemp(prefix="adsa_"))
            tmp_path = d / Path(up.name).name
            tmp_path.write_bytes(up.getbuffer())
            df_prev, err = read_preview(tmp_path)
    if err:
        st.error(err)
    target = None
    if df_prev is not None:
        st.success(f"{len(df_prev)} rows, {df_prev.shape[1]} columns")
        st.header("2. Your goal")
        target = st.selectbox("Column to predict (target)", list(df_prev.columns), index=len(df_prev.columns) - 1)
        goal = st.text_input("Goal in your own words", value=f"predict {target}")
        use_ai = st.checkbox("Use the AI language model (needs an API key in .env)", value=True,
                             help="Without it the agent still works, using fixed rules.")
        go = st.button("▶ Start the agent", type="primary")
    else:
        go = False
        st.info("Upload a file to begin.")

# ------------------------------------------------------------------ run
if go and tmp_path is not None and target:
    labels = dict(STAGES)
    order = [k for k, _ in STAGES]
    bar = st.progress(0.0, text="Starting...")
    box = st.status("The agent is working...", expanded=True)

    def progress(stage, msg):
        i = order.index(stage)
        bar.progress(i / len(order), text=f"Step {i + 1} of {len(order)}: {labels[stage]}")
        box.write(f"**{labels[stage]}**: {msg}")

    out = Path(tempfile.mkdtemp(prefix="adsa_out_"))
    run = run_pipeline(tmp_path, target, goal, out, use_llm=use_ai, progress=progress)
    bar.progress(1.0, text="Finished")
    box.update(label="Finished" if run["ok"] else "Finished with problems", state="complete" if run["ok"] else "error", expanded=False)
    st.session_state["run"] = {k: v for k, v in run.items() if k != "state"}
    st.session_state["log"] = run["state"].log if run.get("state") else []
    st.session_state["name"] = up.name

# ------------------------------------------------------------------ results
run = st.session_state.get("run")
if run is None:
    st.markdown("""#### How it works
1. Upload a CSV or Excel file in the sidebar.
2. Choose the column you want to predict.
3. Press **Start the agent**.

The agent cleans your data, draws charts, tries several models and picks the best one. It also shows which factors matter most and why. Every step is saved in the **Decision log** tab, so nothing is hidden.""")
    st.stop()

out = Path(run["out_dir"])
if run["error"]:
    st.error(run["error"])
if run["llm_note"]:
    st.warning(run["llm_note"])
st.caption(f"File: {st.session_state.get('name', '')} · mode: {'AI-assisted (' + run['llm'] + ')' if run['llm'] else 'rule-based (no AI)'}")

tabs = st.tabs(["Summary", "Cleaning", "Charts", "Models", "Why it predicts this", "Decision log", "Downloads"])
rec = recommendation(run)
with tabs[0]:
    for t in rec["summary"]:
        st.markdown(f"- {t}")
    if rec["cautions"]:
        st.subheader("Cautions")
        for t in rec["cautions"]:
            st.warning(t)
    st.subheader("Suggested next steps")
    for t in rec["next"]:
        st.markdown(f"- {t}")
    st.subheader("What the agent did")
    st.dataframe(pd.DataFrame([{"Stage": s["label"], "Result": s["status"], "Detail": s["message"], "Seconds": s["seconds"]} for s in run["stages"].values()]),
                 hide_index=True)

with tabs[1]:
    c = run["clean"]
    if c:
        a, b, d = st.columns(3)
        a.metric("Rows loaded", c["rows_before"])
        b.metric("Rows after cleaning", c["rows_after"], delta=c["rows_after"] - c["rows_before"])
        d.metric("Columns after cleaning", c["cols_after"], delta=c["cols_after"] - c["cols_before"])
        for n in c["notes"]:
            st.markdown(f"- {n}")
        if c["actions"]:
            st.dataframe(pd.DataFrame([{"Tool": x["tool"], "Result": "ok" if x["ok"] else "refused", "What happened": x["result"], "Why": x["why"]} for x in c["actions"]]),
                         hide_index=True)
    else:
        st.info("Cleaning did not run.")

with tabs[2]:
    if run["eda"]:
        show_insights(run["eda"].get("insights", []))
        show_charts(out / "eda", run["eda"]["charts"])
    else:
        st.info("The exploration step did not finish.")

with tabs[3]:
    m = run["model"]
    if m:
        w, d = m["winner"], m["data"]
        a, b = st.columns(2)
        a.metric(f"Chosen model ({d['primary_text']}, test rows)", f"{w['test']['primary']:.3f}")
        b.metric("Cross-validation score", f"{w['cv_primary']:.3f}")
        st.markdown(f"**{w['name']}**{' (tuned)' if w['tuned'] else ''}")
        from adsa.model_agent import table_rows
        st.dataframe(pd.DataFrame([{"Model": r["name"] + (" (chosen)" if r["chosen"] else ""), "CV score": round(r["cv"], 3),
                                    "Test score": None if r["test"] is None else round(r["test"], 3)} for r in table_rows(m)]), hide_index=True)
        show_insights(m["insights"])
        show_charts(out / "model", m["charts"])
    else:
        st.info(run["stages"]["model"]["message"] or "No model was trained.")

with tabs[4]:
    x = run["explain"]
    if x:
        st.caption(f"Method: {x['method']} · rows explained: {x['n_explained']}")
        show_insights(x["insights"])
        show_charts(out / "explain", x["charts"])
    else:
        st.info(run["stages"]["explain"]["message"] or "This step did not run.")

with tabs[5]:
    log = st.session_state.get("log", [])
    if log:
        log_df = pd.DataFrame(log).drop(columns=["action"], errors="ignore")   # function names mean nothing to a normal user
        st.dataframe(log_df.rename(columns={"step": "Step", "detail": "What the agent did"}), hide_index=True, use_container_width=True)
    else:
        st.info("No log.")

with tabs[6]:
    rf = run.get("report_file")
    if rf and Path(rf).exists():
        st.download_button("⬇ Final report (HTML, charts included)", Path(rf).read_bytes(), "adsa_final_report.html", "text/html")
    for fname, label, mime in [("model/test_predictions.csv", "Predictions on the test rows (CSV: actual vs predicted)", "text/csv"),
                               ("model/best_model.joblib", "Trained model (joblib)", "application/octet-stream"),
                               ("model/model_comparison.csv", "Model comparison (CSV)", "text/csv"),
                               ("decision_log.json", "Decision log (JSON)", "application/json")]:
        p = out / fname
        if p.exists():
            st.download_button(f"⬇ {label}", p.read_bytes(), Path(fname).name, mime, key=fname)
