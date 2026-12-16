"""Run the WHOLE agent from the terminal (Steps 1-7).

  python run_all.py                                       (sample churn data)
  python run_all.py yourfile.csv your_target_column [goal words]
  python run_all.py yourfile.csv your_target_column --rules-only      (no language model)

Output: outputs/run/final_report.html  (open in a browser)  + eda/, model/, explain/ folders + decision_log.json
"""
import sys

from adsa.pipeline import STAGES, run_pipeline

args = [a for a in sys.argv[1:] if not a.startswith("--")]
rules_only = "--rules-only" in sys.argv
path = args[0] if len(args) > 0 else "data/sample_churn.csv"
target = args[1] if len(args) > 1 else "churn"
goal = " ".join(args[2:]) if len(args) > 2 else f"predict {target}"

labels = dict(STAGES)
run = run_pipeline(path, target, goal, "outputs/run", use_llm=not rules_only,
                   progress=lambda k, msg: print(f"[{k}] {msg}"))
print(f"\nLanguage model: {run['llm'] or 'none (rules only)'}" + (f"   ({run['llm_note']})" if run["llm_note"] else ""))
for k, s in run["stages"].items():
    print(f"  {labels[k]:<42} {s['status']:<8} {s['message']}")
if run["error"]:
    print("\nProblem:", run["error"])
if run["report_file"]:
    print("\nFinal report:", run["report_file"], " (open it in your browser)")
sys.exit(0 if run["ok"] else 1)
