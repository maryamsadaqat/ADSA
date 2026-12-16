"""LLM client: talks to Qwen3-8B through Hugging Face Inference Providers.

Three jobs:
  1. find the access token safely (environment variable or a .env file; never hard-coded, never printed)
  2. send a chat request and return the text answer
  3. turn the model's answer into a Python dictionary (models often wrap JSON in extra text)
"""
import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from adsa import config

TOKEN_NAMES = ("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "HUGGING_FACE_HUB_TOKEN")
# Cloudflare (in front of Groq and others) rejects the default "Python-urllib" name with HTTP 403 / error 1010.
USER_AGENT = "adsa-agent/1.0"


class LLMError(Exception):
    """The model could not be reached or gave an unusable reply (message is safe to show)."""


class LLMHTTPError(LLMError):
    """The service answered with an HTTP error. Keeps the status code and any 'retry after' hint."""

    def __init__(self, message, status=None, retry_after=None):
        super().__init__(message)
        self.status, self.retry_after = status, retry_after


# ---------------------------------------------------------------- token handling
def load_setting(names, default=None):
    """Read a setting from environment variables first, then from a .env file. Returns default if absent."""
    names = (names,) if isinstance(names, str) else tuple(names)
    for name in names:
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip()
    for path in (Path.cwd() / ".env", Path(__file__).resolve().parent.parent / ".env"):
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() in names:
                value = value.strip().strip('"').strip("'")
                if value:
                    return value
    return default


def load_token():
    """Return the Hugging Face token, or None."""
    return load_setting(TOKEN_NAMES)


# ---------------------------------------------------------------- reading the model's answer
def strip_thinking(text: str) -> str:
    """Qwen3 may put its private reasoning inside <think>...</think>. Remove it."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return re.sub(r"^.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()  # unclosed opening tag


def extract_json(text: str) -> dict:
    """Find the JSON object in an answer, even if it is wrapped in ```json fences or extra sentences."""
    text = strip_thinking(text or "")
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = [fenced.group(1)] if fenced else []
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for cand in candidates:
        try:
            value = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("no valid JSON object found in the model's answer")


# ---------------------------------------------------------------- the client
class HFChatClient:
    """Minimal chat client. Any object with a chat(messages) -> str method can replace it (used in tests)."""

    backend = "huggingface"

    def __init__(self, token=None, model=None, provider=None):
        self._token = token or load_token()
        if not self._token:
            raise LLMError("No Hugging Face token found. Put HF_TOKEN=hf_... in a file named .env in the project folder.")
        try:
            from huggingface_hub import InferenceClient
        except ImportError as exc:
            raise LLMError("Package 'huggingface_hub' is not installed. Run: pip install huggingface_hub") from exc
        self.model = model or config.LLM_MODEL
        self._client = InferenceClient(provider=provider or config.LLM_PROVIDER,
                                       api_key=self._token, timeout=config.LLM_TIMEOUT)

    def _safe(self, text: str) -> str:
        return text.replace(self._token, "hf_***") if self._token else text

    def chat(self, messages: list) -> str:
        try:
            response = self._client.chat_completion(
                messages=messages, model=self.model,
                max_tokens=config.LLM_MAX_TOKENS, temperature=config.LLM_TEMPERATURE)
        except Exception as exc:   # network, wrong token, quota used up, model unavailable...
            msg = self._safe(f"{type(exc).__name__}: {exc}")
            if "402" in msg or "Payment Required" in msg:
                msg += ("\n  -> No Hugging Face credits left. Either add credits, or run the model free on your own "
                        "computer: put LLM_BACKEND=ollama in .env (see the setup guide).")
            raise LLMError(msg) from exc
        try:
            content = response.choices[0].message.content or ""
        except (AttributeError, IndexError) as exc:
            raise LLMError("The model returned an empty or unexpected response.") from exc
        return content


# ---------------------------------------------------------------- other backends (plain HTTP, no extra packages)
def _post_json(url: str, payload: dict, headers: dict, timeout: float, bypass_proxy: bool = False) -> dict:
    """POST JSON and return the decoded JSON reply. All failures become LLMError with a readable message."""
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT, **headers})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if bypass_proxy \
        else urllib.request.build_opener()
    try:
        with opener.open(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        try:
            retry_after = float(exc.headers.get("Retry-After")) if exc.headers.get("Retry-After") else None
        except ValueError:
            retry_after = None
        raise LLMHTTPError(f"HTTP {exc.code} from {urlparse(url).netloc}: {body}", exc.code, retry_after) from exc
    except (socket.timeout, TimeoutError) as exc:
        raise LLMError(f"Timed out after {timeout:.0f}s waiting for {urlparse(url).netloc}.") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"Cannot connect to {urlparse(url).netloc}: {exc.reason}") from exc
    except json.JSONDecodeError as exc:
        raise LLMError("The server did not return valid JSON.") from exc


def _get_json(url: str, headers: dict, timeout: float) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **headers}, method="GET")
    try:
        with urllib.request.build_opener().open(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise LLMHTTPError(f"HTTP {exc.code} from {urlparse(url).netloc}: "
                           f"{exc.read().decode('utf-8', errors='replace')[:300]}", exc.code) from exc
    except (socket.timeout, TimeoutError) as exc:
        raise LLMError(f"Timed out waiting for {urlparse(url).netloc}.") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"Cannot connect to {urlparse(url).netloc}: {exc.reason}") from exc
    except json.JSONDecodeError as exc:
        raise LLMError("The server did not return valid JSON.") from exc


class OllamaChatClient:
    """Runs Qwen3-8B on YOUR computer through Ollama (free, private, offline). Install from ollama.com."""
    backend = "ollama"

    def __init__(self, url=None, model=None):
        self.url = (url or config.OLLAMA_URL).rstrip("/")
        self.model = model or config.OLLAMA_MODEL

    def chat(self, messages: list) -> str:
        payload = {"model": self.model, "messages": messages, "stream": False,
                   "options": {"temperature": config.LLM_TEMPERATURE, "num_ctx": config.OLLAMA_NUM_CTX,
                               "num_predict": config.LLM_MAX_TOKENS}}
        try:
            data = _post_json(f"{self.url}/api/chat", payload, {}, config.LOCAL_TIMEOUT, bypass_proxy=True)
        except LLMError as exc:
            hint = ""
            if "Cannot connect" in str(exc):
                hint = " Is Ollama running? Start the Ollama app (or run: ollama serve)."
            elif "404" in str(exc):
                hint = f" The model may not be downloaded yet. Run: ollama pull {self.model}"
            raise LLMError(str(exc) + hint) from exc
        try:
            return data["message"]["content"] or ""
        except (KeyError, TypeError) as exc:
            raise LLMError("Ollama returned an unexpected response.") from exc


class OpenAICompatClient:
    """Any service that speaks the OpenAI chat format (Groq, OpenRouter, LM Studio, vLLM, ...).

    Extras for free plans: waits and retries when the service says 'too many requests' (HTTP 429),
    and asks for JSON-only answers (JSON mode) when the service supports it.
    """
    backend = "openai"
    key_names = ("LLM_API_KEY",)
    use_json_mode = True

    def __init__(self, base_url=None, api_key=None, model=None):
        self.base_url = (base_url or load_setting("LLM_BASE_URL") or "").rstrip("/")
        self.model = model or load_setting("LLM_MODEL")
        self._key = api_key if api_key is not None else load_setting(self.key_names, "")
        if not self.base_url or not self.model:
            raise LLMError("For LLM_BACKEND=openai set LLM_BASE_URL and LLM_MODEL (and LLM_API_KEY) in .env.")
        self._sleep = time.sleep          # replaced in tests so they do not really wait

    def _headers(self):
        return {"Authorization": f"Bearer {self._key}"} if self._key else {}

    def _mask(self, text: str) -> str:
        return text.replace(self._key, "***") if self._key else text

    def _send(self, payload: dict) -> dict:
        host = urlparse(self.base_url).hostname or ""
        return _post_json(f"{self.base_url}/chat/completions", payload, self._headers(), config.LLM_TIMEOUT,
                          bypass_proxy=host in ("localhost", "127.0.0.1"))

    def chat(self, messages: list) -> str:
        payload = {"model": self.model, "messages": messages,
                   "max_tokens": config.LLM_MAX_TOKENS, "temperature": config.LLM_TEMPERATURE}
        if self.use_json_mode:
            payload["response_format"] = {"type": "json_object"}
        waits = 0
        while True:
            try:
                data = self._send(payload)
                break
            except LLMHTTPError as exc:
                if exc.status == 400 and "response_format" in payload:      # model does not support JSON mode
                    del payload["response_format"]
                    self.use_json_mode = False
                    continue
                if exc.status == 429 and waits < config.LLM_RATE_LIMIT_RETRIES:
                    waits += 1
                    wait = min(exc.retry_after if exc.retry_after is not None else 10 * waits,
                               config.LLM_RETRY_WAIT_MAX)
                    self._sleep(wait)
                    continue
                raise LLMError(self._mask(self._explain(exc))) from exc
            except LLMError as exc:
                raise LLMError(self._mask(str(exc))) from exc
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("The service returned an unexpected response.") from exc

    def _explain(self, exc: LLMHTTPError) -> str:
        return str(exc)


class GroqChatClient(OpenAICompatClient):
    """Groq: fast hosted open-weight models with a free plan (rate-limited). Key from console.groq.com."""
    backend = "groq"
    key_names = ("GROQ_API_KEY",)

    def __init__(self, api_key=None, model=None):
        key = api_key if api_key is not None else load_setting(self.key_names)
        if not key:
            raise LLMError("No Groq API key found. Put GROQ_API_KEY=gsk_... in a file named .env in the project folder.")
        super().__init__(base_url=config.GROQ_BASE_URL, api_key=key,
                         model=model or load_setting("GROQ_MODEL") or config.GROQ_DEFAULT_MODEL)

    def list_models(self) -> list:
        """Model ids this API key can actually use."""
        try:
            data = _get_json(f"{self.base_url}/models", self._headers(), config.LLM_TIMEOUT)
            return sorted(m["id"] for m in data.get("data", []))
        except LLMError as exc:
            raise LLMError(self._mask(self._explain(exc) if isinstance(exc, LLMHTTPError) else str(exc))) from exc

    def _explain(self, exc: LLMHTTPError) -> str:
        hints = {
            401: "The API key is wrong or was deleted. Check GROQ_API_KEY in .env.",
            403: ("Access was refused. If the message mentions 'error code: 1010' it is a Cloudflare block of this "
                  "program's request (not your key or model): check you have the latest llm.py. Otherwise the key or "
                  "project may not be allowed to use this model; check the model name and your project's model limits."),
            404: f"Model '{self.model}' was not found for your account. Run test_llm_connection.py to see the available models.",
            413: "The request is too big for the free plan. Try a smaller dataset or fewer columns.",
            429: "Free-plan rate limit reached even after waiting. Wait a few minutes and try again.",
        }
        return f"{exc}\n  -> {hints[exc.status]}" if exc.status in hints else str(exc)


def make_client():
    """Create the client chosen by LLM_BACKEND (environment variable or .env). Default: groq."""
    backend = (load_setting("LLM_BACKEND", "groq") or "groq").lower()
    if backend in ("huggingface", "hf"):
        return HFChatClient()
    if backend == "groq":
        return GroqChatClient()
    if backend == "ollama":
        return OllamaChatClient(url=load_setting("OLLAMA_URL"), model=load_setting("OLLAMA_MODEL"))
    if backend in ("openai", "openai_compatible"):
        return OpenAICompatClient()
    raise LLMError(f"Unknown LLM_BACKEND '{backend}'. Use: groq, huggingface, ollama or openai.")
