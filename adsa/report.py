"""Step 7: the final report. ONE self-contained HTML file (charts are embedded), so it can be emailed or printed.

The text is computed from the stored results (never invented). AI sentences are marked and number-checked in the earlier steps.
"""
import base64
import html
import mimetypes
from pathlib import Path

e = html.escape

LIMITS = [
    "The explanations show what the model uses, not what causes the outcome in real life.",
    "Results come from one fixed split (80% train / 20% test). A different split would give slightly different numbers.",
    "Cleaning was decided on the whole file before the split, which can make scores a little optimistic.",
    "The agent chooses from a small menu of models (linear, random forest, gradient boosting) and does not tune decision thresholds.",
    "AI-written sentences are marked; numbers in them are checked against the results, but their wording is not.",
    "Always check the warnings before relying on the model.",
]


def _img(base: Path, name: str, alt: str) -> str:
    p = base / name
    if not p.exists():
        return ""
    mime = mimetypes.guess_type(str(p))[0] or "image/png"
    data = base64.b64encode(p.read_bytes()).decode()
    return f'<img src="data:{mime};base64,{data}" alt="{e(alt)}">'


def _figs(base: Path, charts: list) -> str:
    out = ""
    for c in charts:
        im = _img(base, Path(c["file"]).name, c.get("title", ""))
        if im:
            out += f'<figure>{im}<figcaption><b>{e(c.get("title", ""))}.</b> {e(c.get("caption", ""))}</figcaption></figure>'
    return f'<div class="grid">{out}</div>' if out else ""


def _insights(items: list) -> str:
    def li(i):
        flag = "" if i["verified"] else f' <span class="warn">unverified numbers: {e(", ".join(i["unmatched"]))}</span>'
        tag = '<span class="tag">AI</span> ' if i["source"] == "llm" else ""
        return f"<li>{tag}{e(i['text'])}{flag}</li>"
    return "<ul>" + "".join(li(i) for i in items) + "</ul>" if items else ""


def recommendation(run: dict) -> dict:
    """Plain-language summary + cautions + next steps, computed from the results."""
    m, x = run.get("model"), run.get("explain")
    if not m:
        return {"summary": ["The agent could not train a model on this data. See the reason above."], "cautions": [], "next": ["Fix the problem named above and run again."]}
    w, d = m["winner"], m["data"]
    summary = [f"The chosen model is {w['name']}. On the {d['test_rows']} test rows it scored {w['test']['primary']:.3f} ({d['primary_text']}); "
               f"during cross-validation it scored {w['cv_primary']:.3f}."]
    if m.get("naive_baseline"):
        nb = m["naive_baseline"]
        summary.append(f"A model that always guesses the same answer ({nb['text']}) would score {nb['value']:.3f}.")
    summary.append("The model beats the simple baseline by a clear margin." if m.get("beats_baseline")
                   else "The model does NOT clearly beat the simple baseline, so its predictions add little.")
    if x and x.get("features"):
        names = ", ".join(f"'{f['name']}'" for f in x["features"][:3])
        summary.append(f"The features it relies on most are {names}.")
    cautions = list(m.get("warnings", [])) + [w for w in (x.get("warnings", []) if x else []) if not w.startswith("SHAP explained a random sample")]
    nxt = []
    text = " ".join(cautions).lower()
    if not m.get("beats_baseline"):
        nxt.append("Look for more informative columns or more rows; the current ones barely help the model.")
    if "overfit" in text or "memoris" in text or "gap" in text:
        nxt.append("The model fits training rows much better than new rows. More data or a simpler model usually helps.")
    if "leak" in text:
        nxt.append("Check the flagged column: it may reveal the answer and would not exist at prediction time.")
    if "small" in text:
        nxt.append("The test set is small, so treat the scores as rough.")
    if x is None:
        nxt.append("The explanation step did not finish; run again or read the reason shown above.")
    if not nxt:
        nxt.append("Validate the model on a fresh dataset before using it for real decisions.")
    return {"summary": summary, "cautions": cautions, "next": nxt}


def build_report(run: dict, state, out_dir) -> Path:
    out_dir = Path(out_dir)
    c, eda, m, x = run["clean"], run.get("eda"), run.get("model"), run.get("explain")
    rec = recommendation(run)
    mode_text = f"AI-assisted ({run['llm']})" if run.get("llm") else "rule-based (no AI)"

    # stage table
    stage_rows = "".join(f"<tr><td>{e(s['label'])}</td><td class='st-{s['status']}'>{e(s['status'])}</td><td>{e(s['message'])}</td><td>{s['seconds']}s</td></tr>"
                         for s in run["stages"].values())
    body = f"""<h1>ADSA final report: {e(state.source_name)}</h1>
<p class="meta">Goal: {e(run['goal'])} &middot; target column: {e(str(run['target']))} &middot; run on {e(run['started'])} &middot; mode: {e(mode_text)}</p>
{('<p class="note warn">' + e(run['llm_note']) + '</p>') if run.get('llm_note') else ''}
<h2>1. Summary</h2><ul>{''.join(f'<li>{e(t)}</li>' for t in rec['summary'])}</ul>
{('<h3>Cautions</h3><ul>' + ''.join(f'<li class="warn">{e(t)}</li>' for t in rec['cautions']) + '</ul>') if rec['cautions'] else ''}
<h3>Suggested next steps</h3><ul>{''.join(f'<li>{e(t)}</li>' for t in rec['next'])}</ul>
<h2>2. What the agent did</h2><table><tr><th>Stage</th><th>Result</th><th>Detail</th><th>Time</th></tr>{stage_rows}</table>"""

    if c:
        acts = "".join(f"<tr><td>{e(a['tool'])}</td><td>{'ok' if a['ok'] else 'refused'}</td><td>{e(a['result'])}</td><td>{e(a['why'])}</td></tr>" for a in c["actions"])
        body += f"""<h2>3. Data cleaning</h2><p>{c['rows_before']} rows and {c['cols_before']} columns were loaded; {c['rows_after']} rows and {c['cols_after']} columns remain after cleaning.
Model-ready: {'yes' if c['ready'] else 'no'}.</p>
{('<ul>' + ''.join(f'<li>{e(n)}</li>' for n in c['notes']) + '</ul>') if c['notes'] else ''}
{('<table><tr><th>Tool</th><th>Result</th><th>What happened</th><th>Why</th></tr>' + acts + '</table>') if acts else ''}"""

    if eda:
        body += f"<h2>4. Exploring the data</h2>{_insights(eda.get('insights', []))}{_figs(out_dir / 'eda', eda['charts'])}"
    else:
        body += "<h2>4. Exploring the data</h2><p class='warn'>This step did not finish.</p>"

    if m:
        d, w = m["data"], m["winner"]
        head = ["Model", f"CV {d['primary_text']}", "Test score"]
        rows = ""
        from adsa.model_agent import table_rows
        for r in table_rows(m):
            tp = r["test"]
            rows += f"<tr{' class=win' if r['chosen'] else ''}><td>{e(r['name'])}{' (chosen)' if r['chosen'] else ''}</td><td>{r['cv']:.3f}</td><td>{'-' if tp is None else f'{tp:.3f}'}</td></tr>"
        body += f"""<h2>5. Models compared</h2><p>Models were chosen by cross-validation on {d['train_rows']} training rows only. The {d['test_rows']} test rows were used once, as a final exam.</p>
<table><tr>{''.join(f'<th>{e(h)}</th>' for h in head)}</tr>{rows}</table>
<p class="meta">Row-by-row predictions for the test rows (actual vs predicted) are saved in <b>model/test_predictions.csv</b>.</p>
{_insights(m.get('insights', []))}{_figs(out_dir / 'model', m['charts'])}"""
    else:
        body += f"<h2>5. Models compared</h2><p class='warn'>{e(run['stages']['model']['message'] or 'No model was trained.')}</p>"

    if x:
        body += f"<h2>6. Why the model predicts what it does</h2><p class='meta'>Method: {e(x['method'])}</p>{_insights(x.get('insights', []))}{_figs(out_dir / 'explain', x['charts'])}"
    else:
        body += f"<h2>6. Why the model predicts what it does</h2><p class='warn'>{e(run['stages']['explain']['message'] or 'This step did not run.')}</p>"

    log = "".join(f"<tr><td>{l['step']}</td><td>{e(str(l['action']))}</td><td>{e(str(l['detail']))}</td></tr>" for l in state.log)
    body += f"""<h2>7. Limits of this report</h2><ul>{''.join(f'<li>{e(t)}</li>' for t in LIMITS)}</ul>
<h2>8. Decision log</h2><details><summary>Show all {len(state.log)} recorded steps</summary><table><tr><th>#</th><th>Action</th><th>Detail</th></tr>{log}</table></details>"""

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ADSA final report</title><style>
:root{{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--line:#e7e6e2;--warn:#b45309;--hl:#e8f1fd}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--line:#383835;--warn:#fbbf24;--hl:#1c2f47}}}}
body{{background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif;margin:0 auto;max-width:980px;padding:24px 16px}}
h1{{font-size:1.6rem;margin:0 0 4px}}h2{{font-size:1.2rem;margin-top:34px;border-bottom:1px solid var(--line);padding-bottom:4px}}h3{{font-size:1rem;margin-bottom:0}}
p.meta{{color:var(--ink2);margin:0}}li{{margin:6px 0}}.warn{{color:var(--warn)}}.tag{{background:var(--hl);border-radius:4px;padding:0 5px;font-size:.75em}}
table{{border-collapse:collapse;width:100%;font-size:.88rem;display:block;overflow-x:auto}}td,th{{border-bottom:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}}
tr.win td{{background:var(--hl);font-weight:600}}.st-failed{{color:var(--warn);font-weight:600}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:20px;margin-top:12px}}
figure{{margin:0;border:1px solid var(--line);border-radius:8px;padding:10px}}img{{width:100%;height:auto;border-radius:4px;background:#fcfcfb}}figcaption{{color:var(--ink2);font-size:.9rem;margin-top:8px}}
@media print{{details{{display:block}}figure{{break-inside:avoid}}}}
</style></head><body>{body}</body></html>"""
    path = out_dir / "final_report.html"
    path.write_text(page, encoding="utf-8")
    return path
