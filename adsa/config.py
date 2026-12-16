"""Central settings for the Autonomous Data Science Agent (ADSA)."""

# --- Reasoning model (used from Step 3 onward) ---
LLM_MODEL = "Qwen/Qwen3-8B"      # open-weight model from the proposal
LLM_PROVIDER = "auto"            # Hugging Face Inference Providers

# --- Data validation limits ---
MAX_FILE_MB = 50                 # reject files bigger than this
MIN_ROWS = 20                    # too few rows = not enough to model
MIN_COLUMNS = 2                  # need at least 1 feature + 1 target

# --- Inspection thresholds ---
HIGH_CARDINALITY_RATIO = 0.5     # unique values / rows above this = "almost an ID column"
HIGH_MISSING_PCT = 40.0          # column with more missing than this is flagged "severe"
IMBALANCE_RATIO = 3.0            # majority/minority class ratio above this = imbalanced
CLASSIFICATION_MAX_UNIQUE = 20   # numeric target with <= this many values is treated as classes

# --- Step 2: cleaning settings ---
MISSING_PLACEHOLDERS = ["?", "-", "--", "NA", "N/A", "n/a", "na", "null", "NULL", "None",
                        "none", "nan", "NaN", "missing", "Missing", "unknown", "Unknown"]
DATE_PARSE_MIN_SHARE = 0.9       # text column is a "date" if this share of values parse as dates
ID_NAME_HINTS = ("id", "no", "num", "number", "index", "idx", "key", "code")
OUTLIER_IQR_FACTOR = 1.5         # values beyond Q1 - 1.5*IQR / Q3 + 1.5*IQR are outliers
OUTLIER_ACT_PCT = 1.0            # only treat a column's outliers if they are >= this % of rows
ONEHOT_MAX_UNIQUE = 10           # categorical with <= this many values -> one-hot; more -> label codes

# --- Invalid-value rules (values that are IMPOSSIBLE, not just unusual) ---
# Matched against the words in a column name (age, patient_age, AgeYears ...). (min, max); None = no limit.
VALID_RANGE_HINTS = {
    "age": (0, 120),
    "percent": (0, 100), "pct": (0, 100), "percentage": (0, 100),
    "price": (0, None), "salary": (0, None), "income": (0, None), "amount": (0, None),
    "charges": (0, None), "cost": (0, None), "fee": (0, None), "count": (0, None),
    "quantity": (0, None), "qty": (0, None), "tenure": (0, None), "calls": (0, None),
    "area": (0, None), "weight": (0, None), "height": (0, None), "distance": (0, None),
    "bedrooms": (0, None), "rooms": (0, None),
}
OUTLIER_EXTREME_FACTOR = 3.0     # beyond Q1 - 3*IQR / Q3 + 3*IQR = "extreme": probably a data error

# --- Step 3: LLM agent settings ---
LLM_MAX_ROUNDS = 5               # observe -> reason -> act rounds before the rule-based fallback finishes the job
LLM_MAX_ACTIONS_PER_ROUND = 8    # the model may propose at most this many actions in one answer
LLM_TEMPERATURE = 0.2            # low = more predictable decisions
LLM_MAX_TOKENS = 1000            # maximum length of one answer (the JSON answer is short; small values also save free-plan tokens)
LLM_TIMEOUT = 90                 # seconds to wait for the model
LLM_THINKING = False             # Qwen3 "thinking mode": slower and longer; off is enough for tool choice
LLM_RETRIES = 1                  # extra tries if the answer is not valid JSON
MAX_COLUMNS_IN_PROMPT = 60       # wide datasets are truncated in the prompt

# --- Other LLM backends (set LLM_BACKEND in .env: huggingface | ollama | openai) ---
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "qwen3:8b"        # same Qwen3-8B model, run on your own computer
OLLAMA_NUM_CTX = 8192            # how much text the local model can read at once
LOCAL_TIMEOUT = 300              # local models on a laptop can be slow: wait up to 5 minutes

# --- Groq (hosted open-weight models, free plan with rate limits) ---
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_DEFAULT_MODEL = "llama-3.3-70b-versatile"
GROQ_FALLBACK_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")   # tried in this order if the first is unavailable
LLM_RATE_LIMIT_RETRIES = 3       # when the service says "too many requests", wait and try again this many times
LLM_RETRY_WAIT_MAX = 60          # never wait longer than this many seconds for one retry

# Binary text targets: these labels mean "the class of interest" and are encoded as 1
POSITIVE_LABEL_HINTS = ("yes", "true", "1", "positive", "fraud", "churn", "churned", "default", "spam", "malignant",
                        "disease", "defect", "anomaly", "attack", "fail", "failed")

# --- Step 4: EDA (exploratory data analysis) settings ---
EDA_MAX_CHARTS = 8               # the agent may draw at most this many charts per run
EDA_MAX_FEATURES_IN_PROMPT = 15  # only the strongest features are described to the language model
EDA_HIGH_CORR = 0.85             # two features correlated above this (in absolute value) are "redundant" (carry the same information)
EDA_SKEW_LIMIT = 1.0             # |skewness| above this = clearly lopsided distribution
EDA_SCATTER_MAX_POINTS = 2000    # scatter plots draw a random sample of at most this many rows
EDA_MAX_CLASSES_COLORED = 8      # more target classes than this -> one colour and the smallest classes folded into "Other"
EDA_HEATMAP_MAX_COLUMNS = 12     # correlation heatmap shows the target plus this many strongest features
EDA_MI_MAX_ROWS = 20000          # mutual information is computed on a random sample of at most this many rows
EDA_DPI = 110                    # picture sharpness (file size grows with it)
EDA_MAX_PAIRS = 10               # redundant pairs listed in the facts
EDA_LLM_MAX_TOKENS = 2500           # answer budget for EDA requests (reasoning models such as gpt-oss spend part of it on thinking)

# --- Step 5: modelling settings ---
MODEL_TEST_SIZE = 0.2            # share of rows locked away as the final exam (never used to choose a model)
MODEL_SEED = 42                  # same seed = same split and same results every time
MODEL_CV_FOLDS = 5               # cross-validation folds on the training part
MODEL_MIN_ROWS = 40              # fewer rows than this: refuse to model (results would be meaningless)
MODEL_MIN_CLASS_ROWS = 5         # every target class needs at least this many rows
MODEL_CV_MAX_ROWS = 20000        # bigger training sets: cross-validation uses a sample of this size (keeps it fast)
MODEL_TUNE_ITER = 8              # random settings tried when tuning the winning model
MODEL_TUNE_MIN_ROWS = 100        # no tuning below this many training rows
MODEL_TUNE_MIN_GAIN = 0.005      # tuned model must beat the untuned one by this much, otherwise it is not used
MODEL_TIE = 0.002                # scores closer than this are a tie: the simpler model wins
MODEL_BASELINE_MARGIN = 0.02     # winner must beat the "always guess the common answer" baseline by this much
MODEL_OVERFIT_GAP = 0.15         # training score minus cross-validation score above this = overfitting warning
MODEL_STABILITY_GAP = 0.10       # cross-validation score vs final-exam score differ more than this = warning
MODEL_LEAKAGE_CORR = 0.95        # one feature this correlated with the target = suspiciously perfect
MODEL_LLM_MAX_TOKENS = 2500      # answer budget for modelling requests (reasoning models spend part of it on thinking)
MODEL_COMPARE_ALL_MAX_ROWS = 5000   # up to this many training rows ALL model families are compared (cheap); above it the AI's choice is respected

# --- Step 6: explainability settings ---
EXPLAIN_MAX_ROWS = 150           # SHAP explains at most this many test rows (a random sample if the test set is bigger)
EXPLAIN_BACKGROUND = 30          # reference rows SHAP compares against
EXPLAIN_EVAL_BUDGET = 2_000_000  # cap on model evaluations for the slow explainer (wide data -> fewer rows explained)
EXPLAIN_TOP_FEATURES = 10        # features shown in the importance chart
EXPLAIN_BEESWARM = 8             # features shown in the direction ("beeswarm") chart
EXPLAIN_DIRECTION_CORR = 0.3     # |Spearman| above this = a clear direction (higher values push predictions up / down)
EXPLAIN_DOMINANT_SHARE = 60      # one feature with more than this % of the total impact -> warning
EXPLAIN_LLM_MAX_TOKENS = 2500

# --- Titanic round of improvements ---
OUTLIER_CLIP_LOW_PCT = 0.01      # outliers are clipped at the wider of the IQR fence and the 1st/99th percentile (keeps real extremes)
OUTLIER_CLIP_HIGH_PCT = 0.99
OUTLIER_MIN_UNIQUE = 11          # columns with fewer distinct values (counts, classes like Pclass/SibSp) are never clipped
MISSING_FLAG_MIN_PCT = 5.0       # filling a column with >= this % missing also adds a '<col>_was_missing' 0/1 column
MODEL_REG_TOLERANCE = 0.005      # a cautious (regularised) model may lose at most this much CV score to cut overfitting
EDA_MIN_TOP_CHARTS = 2           # always draw feature-vs-target charts for this many strongest features
