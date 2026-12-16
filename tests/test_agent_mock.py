"""Tests for the LLM agent using a FAKE language model (no internet or token needed).

The fake model returns scripted answers, including bad ones, so we can check that the agent loop,
the guardrails and the rule-based fallback behave correctly.

Run from the project folder:   python tests/test_agent_mock.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adsa.agent import run_agent
from adsa.ingestion import load_dataset
from adsa.llm import LLMError

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp())


class FakeLLM:
    """Returns the scripted answers one by one (the last one repeats). An Exception instance is raised."""
    model = "fake-llm"

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), 0

    def chat(self, messages):
        self.calls += 1
        a = self.answers[min(self.calls - 1, len(self.answers) - 1)]
        if isinstance(a, Exception):
            raise a
        return a


def answer(actions, done=False, reasoning="test"):
    return json.dumps({"reasoning": reasoning, "actions": actions, "done": done})


def act(tool, why="", **params):
    return {"tool": tool, "params": params, "why": why}


def churn():
    return load_dataset(ROOT / "data" / "sample_churn.csv", goal="predict customer churn", target="churn")


def fraud_like():
    rng = np.random.default_rng(5)
    n = 1500
    df = pd.DataFrame({"amount": rng.exponential(100, n).round(2), "hour": rng.integers(0, 24, n),
                       "merchant": rng.choice(list("ABC"), n)})
    df["label"] = np.where(rng.random(n) < 0.04, "fraud", "legit")
    p = TMP / "fraud_like.csv"
    df.to_csv(p, index=False)
    return load_dataset(p, goal="detect fraudulent transactions", target="label")


results = []


def check(name, condition, detail=""):
    results.append(condition)
    print(f"  [{'PASS' if condition else 'FAIL'}] {name} {detail}")


# ---------------------------------------------------------------------------------------------
print("\nTest 1: model gives good answers (wrapped in <think> and ```json```), finishes on its own")
good = ("<think>Let me look at the columns...</think>\nHere is my plan:\n```json\n" + answer([
    act("drop_duplicates"), act("drop_columns", columns=["customer_id"], reason="ID"),
    act("drop_columns", columns=["country"], reason="constant"),
    act("fill_missing", column="monthly_charges", strategy="median"),
    act("fill_missing", column="contract", strategy="mode"),
    act("encode_categorical", column="contract", method="onehot")], done=True) + "\n```")
st = churn()
llm = FakeLLM(good)
r = run_agent(st, llm, verbose=False)
check("mode is 'llm' (no fallback needed)", r["mode"] == "llm", f"(mode={r['mode']})")
check("data is model-ready", r["status"]["ready"])
check("only 1 model call was needed", llm.calls == 1, f"(calls={llm.calls})")
check("model's reasoning is in the decision log", any(e["action"] == "llm_reasoning" for e in st.log))

# ---------------------------------------------------------------------------------------------
print("\nTest 2: model answers with garbage twice -> rule-based fallback finishes the job")
st = churn()
llm = FakeLLM("I think you should clean the data :)", "still no json, sorry")
r = run_agent(st, llm, verbose=False)
check("mode is 'rules'", r["mode"] == "rules", f"(mode={r['mode']})")
check("model was asked twice (1 retry)", llm.calls == 2, f"(calls={llm.calls})")
check("data is model-ready", r["status"]["ready"])
check("fallback is recorded in the log", any(e["action"] == "fallback_to_rules" for e in st.log))

# ---------------------------------------------------------------------------------------------
print("\nTest 3: unsafe/invalid requests are refused; early 'done' is not trusted; model recovers")
bad_round = answer([
    act("delete_everything"),                                   # unknown tool
    act("drop_columns", columns=["churn"], reason="oops"),      # drops the target
    act("drop_columns", columns=["no_such_column"]),            # unknown column
    act("fill_missing", column="contract", strategy="mean"),   # mean on text
], done=True)                                                    # claims done too early
fix_round = answer([
    act("drop_duplicates"), act("drop_columns", columns=["customer_id", "country"], reason="useless"),
    act("fill_missing", column="monthly_charges"), act("fill_missing", column="contract"),
    act("encode_categorical", column="contract")], done=True)
st = churn()
r = run_agent(st, FakeLLM(bad_round, fix_round), verbose=False)
refused = [a for a in r["actions"] if not a["ok"]]
check("all 4 bad requests were refused", len(refused) == 4, f"(refused={len(refused)})")
check("target column still exists", "churn" in st.df.columns)
check("early 'done' did not stop the loop; model fixed it in round 2", r["mode"] == "llm" and r["rounds"] == 2,
      f"(mode={r['mode']}, rounds={r['rounds']})")
check("data is model-ready", r["status"]["ready"])

# ---------------------------------------------------------------------------------------------
print("\nTest 4: network failure on the first call -> rule-based fallback, agent still finishes")
st = churn()
r = run_agent(st, FakeLLM(LLMError("ConnectionError: no internet")), verbose=False)
check("mode is 'rules'", r["mode"] == "rules")
check("reason is reported", "no internet" in (r["fallback_reason"] or ""))
check("data is model-ready", r["status"]["ready"])

# ---------------------------------------------------------------------------------------------
print("\nTest 5: model decides to KEEP outliers of 'amount' (fraud); the fallback must respect that")
st = fraud_like()
original_max = float(st.df["amount"].max())
keep = answer([act("keep_as_is", column="amount", reason="extreme amounts may be fraud"),
               act("encode_categorical", column="merchant"), act("encode_target")])
r = run_agent(st, FakeLLM(keep, "garbage", "garbage"), verbose=False)   # then LLM breaks -> fallback finishes
check("data is model-ready", r["status"]["ready"])
check("'amount' was NOT clipped", float(st.df["amount"].max()) == original_max,
      f"(max before={original_max}, after={float(st.df['amount'].max())})")
check("decision is in the log", any(e["action"] == "keep_as_is" for e in st.log))
check("rare class 'fraud' is encoded as 1 (the class of interest)", st.target_mapping.get("fraud") == 1,
      f"(mapping={st.target_mapping})")
check("target column now holds ~4% ones (the frauds), not ~96%", 0.01 < st.df["label"].mean() < 0.10,
      f"(share of 1s = {st.df['label'].mean():.3f})")

# ---------------------------------------------------------------------------------------------
print("\nTest 6: model supplies a valid range from the column MEANING (score is out of 10)")
rng = np.random.default_rng(9)
df = pd.DataFrame({"score": rng.integers(0, 11, 400).astype(float), "hours": rng.normal(5, 1, 400).round(1),
                   "passed": rng.integers(0, 2, 400)})
df.loc[3, "score"] = 99          # impossible, but 'score' is not in the built-in name rules
p = TMP / "scores.csv"
df.to_csv(p, index=False)
st = load_dataset(p, goal="predict who passes", target="passed")
fix = answer([act("handle_invalid_values", column="score", min_value=0, max_value=10, why="score is out of 10"),
              act("fill_missing", column="score")], done=True)
r = run_agent(st, FakeLLM(fix), verbose=False)
check("99 is gone, max score is now <= 10", float(st.df["score"].max()) <= 10, f"(max={st.df['score'].max()})")
check("data is model-ready", r["status"]["ready"])

# ---------------------------------------------------------------------------------------------
print("\nTest 7: the model never sees raw rows, only the summary")
captured = {}


class Spy(FakeLLM):
    def chat(self, messages):
        captured["text"] = "\n".join(m["content"] for m in messages)
        return super().chat(messages)


st = churn()
run_agent(st, Spy(good), verbose=False)
check("no customer id value (e.g. CUST00042) appears in the prompt", "CUST000" not in captured["text"])
check("prompt contains the tool menu and the goal", "drop_columns" in captured["text"] and "predict customer churn" in captured["text"])

# ---------------------------------------------------------------------------------------------
print("\nTest 8: real HTTP round trips to a mock server (Ollama style and OpenAI style)")
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from adsa.llm import OllamaChatClient, OpenAICompatClient

SEEN = {"paths": [], "auth": [], "bodies": [], "rl": 0, "ua": []}
REPLY = ("<think>planning</think>```json\n" + answer([
    act("drop_duplicates"), act("drop_columns", columns=["customer_id", "country"], reason="useless"),
    act("fill_missing", column="monthly_charges"), act("fill_missing", column="contract"),
    act("encode_categorical", column="contract")], done=True) + "\n```")


class Mock(BaseHTTPRequestHandler):
    def _send(self, code, obj, extra=None):
        data = json.dumps(obj).encode()
        self.send_response(code)
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        SEEN["ua"].append(self.headers.get("User-Agent"))
        if "Python-urllib" in (self.headers.get("User-Agent") or ""):      # what Cloudflare blocks
            return self._send(403, {"error": "error code: 1010"})
        if self.headers.get("Authorization") != "Bearer gsk_GOOD":
            return self._send(401, {"error": "invalid api key"})
        self._send(200, {"data": [{"id": "openai/gpt-oss-120b"}, {"id": "llama-3.3-70b-versatile"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN["paths"].append(self.path)
        SEEN["auth"].append(self.headers.get("Authorization"))
        SEEN["bodies"].append(body)
        SEEN["ua"].append(self.headers.get("User-Agent"))
        if "Python-urllib" in (self.headers.get("User-Agent") or ""):      # what Cloudflare blocks
            return self._send(403, {"error": "error code: 1010"})
        model = body.get("model")
        if model == "rate-limited":
            SEEN["rl"] += 1
            if SEEN["rl"] <= 2:
                return self._send(429, {"error": "rate limit"}, {"Retry-After": "7"})
        if model == "always-429":
            return self._send(429, {"error": "rate limit"})
        if model == "no-json-model" and "response_format" in body:
            return self._send(400, {"error": "response_format is not supported by this model"})
        if model == "echo-key":
            return self._send(500, {"error": "boom for key gsk_GOOD"})
        if body.get("model") == "missing-model":
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'{"error":"model not found"}')
            return
        out = ({"message": {"role": "assistant", "content": REPLY}} if self.path == "/api/chat"
               else {"choices": [{"message": {"role": "assistant", "content": REPLY}}]})
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


server = HTTPServer(("127.0.0.1", 0), Mock)
threading.Thread(target=server.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{server.server_port}"

st = churn()
r = run_agent(st, OllamaChatClient(url=base, model="qwen3:8b"), verbose=False)
check("Ollama client: agent finished in LLM mode", r["mode"] == "llm" and r["status"]["ready"], f"(mode={r['mode']})")
check("Ollama client: used /api/chat and asked for a large context window",
      SEEN["paths"][-1] == "/api/chat" and SEEN["bodies"][-1]["options"]["num_ctx"] >= 8192)

st = churn()
r = run_agent(st, OpenAICompatClient(base_url=base + "/v1", api_key="SECRET-KEY", model="some-model"), verbose=False)
check("OpenAI-style client: agent finished in LLM mode", r["mode"] == "llm" and r["status"]["ready"], f"(mode={r['mode']})")
check("OpenAI-style client: sent the key as a Bearer header", SEEN["auth"][-1] == "Bearer SECRET-KEY")

try:
    OllamaChatClient(url=base, model="missing-model").chat([{"role": "user", "content": "hi"}])
    check("missing model gives a helpful error", False)
except LLMError as e:
    check("missing model gives a helpful error (mentions ollama pull)", "ollama pull" in str(e))

st = churn()
r = run_agent(st, OllamaChatClient(url="http://127.0.0.1:9", model="qwen3:8b"), verbose=False)
check("Ollama not running -> rule-based fallback still finishes", r["mode"] == "rules" and r["status"]["ready"])
check("fallback reason tells the user to start Ollama", "Ollama" in (r["fallback_reason"] or ""))
# ---------------------------------------------------------------------------------------------
print("\nTest 9: Groq backend (free plan): rate limits, JSON mode, model list, key safety")
import adsa.config as cfg
from adsa.llm import GroqChatClient

cfg.GROQ_BASE_URL = base + "/v1"
waited = []


def groq(model, key="gsk_GOOD"):
    c = GroqChatClient(api_key=key, model=model)
    c._sleep = waited.append        # record the waits instead of really sleeping
    return c


c = groq("openai/gpt-oss-120b")
check("requests carry a proper User-Agent (Cloudflare blocks 'Python-urllib')",
      all(ua and "Python-urllib" not in ua for ua in SEEN["ua"]) and len(SEEN["ua"]) > 0, f"(sent: {set(SEEN['ua'])})")
check("lists the models the key can use", c.list_models() == ["llama-3.3-70b-versatile", "openai/gpt-oss-120b"])
try:
    groq("x", key="gsk_BAD").list_models()
    check("wrong key gives a clear message", False)
except LLMError as e:
    check("wrong key gives a clear message", "API key is wrong" in str(e))

st = churn()
r = run_agent(st, groq("llama-3.3-70b-versatile"), verbose=False)
check("full agent run through the Groq client", r["mode"] == "llm" and r["status"]["ready"], f"(mode={r['mode']})")
check("asked for JSON-only answers (JSON mode)", SEEN["bodies"][-1].get("response_format") == {"type": "json_object"})
check("'/no_think' is NOT sent to a non-Qwen model", "/no_think" not in SEEN["bodies"][-1]["messages"][-1]["content"])

waited.clear()
out = groq("rate-limited").chat([{"role": "user", "content": "hi"}])
check("rate limit (429) twice -> waits as told by the service, then succeeds", waited == [7.0, 7.0] and "drop_duplicates" in out,
      f"(waits={waited})")

waited.clear()
try:
    groq("always-429").chat([{"role": "user", "content": "hi"}])
    check("endless rate limit ends with a clear error", False)
except LLMError as e:
    check("endless rate limit: gives up after 3 waits with advice", len(waited) == 3 and "Wait a few minutes" in str(e),
          f"(waits={len(waited)})")

out = groq("no-json-model").chat([{"role": "user", "content": "hi"}])
check("model without JSON mode: retried without it and worked", "drop_duplicates" in out)

try:
    groq("echo-key").chat([{"role": "user", "content": "hi"}])
except LLMError as e:
    check("API key never appears in an error message", "gsk_GOOD" not in str(e) and "***" in str(e))

st = churn()
r = run_agent(st, groq("always-429"), verbose=False)
check("Groq down/limited -> rule-based fallback still finishes", r["mode"] == "rules" and r["status"]["ready"])


# ---- duplicates are judged on the ORIGINAL row (Titanic-style data: IDs dropped, many look-alike rows)
from adsa.tools.registry import run_tool as _rt
_n = 300
_df = pd.DataFrame({"PassengerId": range(1, _n + 1), "Sex": np.random.default_rng(1).choice(["m", "f"], _n),
                    "Fare": np.random.default_rng(2).choice([7.25, 8.05, 13.0], _n), "Survived": np.random.default_rng(3).integers(0, 2, _n)})
_df = pd.concat([_df, _df.sample(5, random_state=0)], ignore_index=True)
_p = TMP / "lookalike.csv"
_df.to_csv(_p, index=False)
_st = load_dataset(_p, goal="x", target="Survived")
_rt(_st, "drop_columns", columns=["PassengerId"], reason="id")
_rt(_st, "drop_duplicates")
check("dropping IDs then duplicates removes only the 5 TRUE duplicates, not look-alike records", len(_st.df) == _n)
check("fingerprint stays aligned with the data after row removal", len(_st.fingerprint) == len(_st.df))

server.shutdown()

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
