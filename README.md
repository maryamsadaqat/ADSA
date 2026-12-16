# ADSA: Autonomous Data Science Agent

ADSA acts like a junior data scientist. You upload a CSV or Excel file and choose the column you want to predict.
The agent then works through the whole job on its own:

1. **Reads and inspects** the file and finds problems (missing values, duplicates, odd values).
2. **Cleans** the data and writes every change into a decision log.
3. **Explores** the data and draws charts (EDA).
4. **Trains and compares** several models and picks the best one with fair testing.
5. **Explains** the chosen model with SHAP, in plain language.
6. **Writes a final report** (HTML) that you can open in a browser.

An AI language model (Groq) can write the explanations. Every number it writes is checked against the real results.
Without an API key the agent still runs, using rules only.

## Features
- Streamlit web interface, or run everything from the terminal
- Works with CSV and Excel files (up to 50 MB)
- Automatic cleaning with a decision log of every action and reason
- Model comparison with cross-validation and a simple-guess baseline
- SHAP explanations and ready-made charts
- Final report in one HTML file

## Project structure
```
adsa/                 agent code
  ingestion.py        loads and checks the file
  planner.py, agent.py          cleaning plan and agent loop
  eda_agent.py, model_agent.py, explain_agent.py   one agent per stage
  pipeline.py         runs all stages in order
  report.py           builds the final report
  llm.py, config.py   language model clients and settings
  tools/              cleaning, inspection, eda, modeling, explain tools
app.py                Streamlit interface
run_all.py            run the whole agent from the terminal
test_llm_connection.py   checks your API key and model
tests/                tests (no internet needed)
data/                 sample datasets (churn, fraud, Titanic, insurance)
```

## Setup
Python 3.10 or newer is recommended.

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

python -m venv venv
# Windows (PowerShell):  venv\Scripts\Activate.ps1
# Mac / Linux:           source venv/bin/activate

pip install -r requirements.txt
```

### Optional: AI explanations
1. Get a free API key from [Groq](https://console.groq.com).
2. Copy `.env.example` to `.env` and put your key in it:
   ```
   LLM_BACKEND=groq
   GROQ_API_KEY=gsk_your_key_here
   GROQ_MODEL=openai/gpt-oss-120b
   ```
3. Check the connection: `python test_llm_connection.py`

Without a `.env` file the agent runs with rules only. Never upload your `.env` file to GitHub.

## Run
```bash
# Web interface
streamlit run app.py

# Whole agent in the terminal (uses data/sample_churn.csv)
python run_all.py

# Your own file: file, target column, optional goal words
python run_all.py data/insurance.csv charges predict insurance charges
python run_all.py data/titanic_train.csv Survived --rules-only
```
Results are saved in `outputs/run/`: `final_report.html`, `decision_log.json`, and the `eda/`, `model/`, `explain/` folders.

## Tests
```bash
python tests/test_agent_mock.py
python tests/test_eda.py
python tests/test_modeling.py
python tests/test_explain.py
python tests/test_app.py
python tests/test_encodings.py
python tests/test_titanic_like.py
```

## Tech stack
Python, pandas, NumPy, scikit-learn, imbalanced-learn, SHAP, matplotlib, seaborn, plotly, Streamlit, Groq API.

## Notes
- This is a student project. Predictions support decisions and do not replace human judgement.
- The sample datasets are for demonstration. Check each dataset's licence before reusing it.
