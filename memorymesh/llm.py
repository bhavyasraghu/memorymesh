"""LLM clients with graceful fallback.

Works with any of these keys (the provider is detected from the key's prefix):

  Provider      Key looks like   Free option
  ------------  ---------------  -------------------------------------------
  Gemini        AIza...          yes: https://aistudio.google.com/apikey
  Groq          gsk_...          yes: https://console.groq.com/keys
  OpenRouter    sk-or-...        yes (":free" models): https://openrouter.ai/keys
  Claude        sk-ant-...       paid: https://console.anthropic.com
  OpenAI        sk-...           paid: https://platform.openai.com/api-keys
  Ollama        (no key)         local models, e.g. `ollama pull gemma3`
  Custom        anything         any OpenAI-compatible endpoint (base URL + model)

Everything except Gemini goes through the OpenAI-compatible
`/chat/completions` API, so no extra SDK is needed.

Set it up either in the Streamlit sidebar or with environment variables:
  LLM_API_KEY (or GEMINI_API_KEY / OPENAI_API_KEY / GROQ_API_KEY / ...),
  optionally LLM_PROVIDER, LLM_MODEL, LLM_BASE_URL.

If no key is available, or a call fails, every caller falls back to the
rule-based engine, so the system keeps working without internet.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Optional

# ------------------------------------------------------------------ providers
# Model names change often. Each list is tried in order until one works;
# type a model name in the sidebar (or set LLM_MODEL) to use a specific one.
PROVIDERS = {
    "gemini": {"name": "Gemini", "base": None,
               "models": ["gemini-3.5-flash-lite", "gemini-flash-latest"]},
    "groq": {"name": "Groq", "base": "https://api.groq.com/openai/v1",
             "models": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]},
    "openrouter": {"name": "OpenRouter", "base": "https://openrouter.ai/api/v1",
                   "models": ["meta-llama/llama-3.3-70b-instruct:free", "openrouter/auto"]},
    "anthropic": {"name": "Claude", "base": "https://api.anthropic.com/v1",
                  "models": ["claude-haiku-5-5", "claude-sonnet-5-5"]},
    "openai": {"name": "OpenAI", "base": "https://api.openai.com/v1",
               "models": ["gpt-5-mini", "gpt-4.1-mini", "gpt-4o-mini"]},
    "ollama": {"name": "Ollama (local)", "base": "http://localhost:11434/v1",
               "models": ["gemma3", "llama3.2"]},
    "custom": {"name": "Custom", "base": None, "models": []},
}

ENV_KEYS = ["LLM_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY",
            "ANTHROPIC_API_KEY", "OPENAI_API_KEY"]


def detect_provider(key: Optional[str]) -> Optional[str]:
    """Guess the provider from the key's prefix."""
    if not key:
        return None
    k = key.strip()
    if k.startswith("AIza"):
        return "gemini"
    if k.startswith("gsk_"):
        return "groq"
    if k.startswith("sk-or-"):
        return "openrouter"
    if k.startswith("sk-ant-"):
        return "anthropic"
    if k.startswith("sk-"):
        return "openai"
    return None


def _clean(key: Optional[str]) -> Optional[str]:
    return key.strip().strip("'\"") if key else key   # pasted keys often carry spaces or quotes


def load_dotenv(path: str = ".env") -> None:
    """Read KEY=value lines from a .env file into the environment (existing variables win)."""
    try:
        lines = open(path, encoding="utf-8").read().splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            v = v.split(" #", 1)[0].strip().strip("'\"")
            if v and v != "your_key_here":
                os.environ.setdefault(k.strip(), v)


def make_llm(api_key: Optional[str] = None, provider: Optional[str] = None,
             model: Optional[str] = None, base_url: Optional[str] = None):
    """Build the right client for a key. Falls back to environment variables (and .env) for anything not given."""
    load_dotenv()
    key = _clean(api_key) or next((_clean(os.environ[v]) for v in ENV_KEYS if os.environ.get(v)), None)
    provider = provider or os.environ.get("LLM_PROVIDER") or detect_provider(key)
    model = model or os.environ.get("LLM_MODEL") or None
    base_url = base_url or os.environ.get("LLM_BASE_URL") or None
    if provider == "gemini" or (provider is None and key):
        # an unrecognised key is most likely Gemini (the app's default); the error will say if not
        return GeminiLLM(api_key=key, model=model)
    if provider in PROVIDERS:
        return OpenAICompatLLM(provider, api_key=key, model=model, base_url=base_url)
    return GeminiLLM(api_key=key, model=model)


# ------------------------------------------------------------------ Gemini (Google SDK)
class GeminiLLM:
    provider = "gemini"
    provider_name = "Gemini"

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        raw = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.api_key = _clean(raw)
        env_model = model or os.environ.get("GEMINI_MODEL")
        self.models = [env_model] if env_model else list(PROVIDERS["gemini"]["models"])
        self.model_in_use: Optional[str] = None
        self.last_error: Optional[str] = None
        self._client = None
        if self.api_key:
            try:
                from google import genai
                self._client = genai.Client(api_key=self.api_key)
            except Exception as e:  # SDK missing or bad key format
                self.last_error = f"Could not start Gemini client: {e}"
                self._client = None

    @property
    def available(self) -> bool:
        return self._client is not None

    def _generate(self, prompt: str, config: dict) -> Optional[str]:
        """Try the working model first, then the others. A busy model (503) gets one quick retry."""
        if not self._client:
            return None
        errors = []
        for model in _model_order(self.model_in_use, self.models):
            for attempt in range(2):
                try:
                    resp = self._client.models.generate_content(model=model, contents=prompt, config=config)
                    self.model_in_use = model
                    self.last_error = None          # the latest call worked: clear old problems
                    return resp.text
                except Exception as e:
                    msg = str(e)
                    errors.append(f"{model}: {msg}")
                    if attempt == 0 and _is_temporary(msg):
                        time.sleep(1.5)            # brief pause, then retry the same model once
                        continue
                    break
        self.last_error = errors[-1] if errors else "unknown error"
        return None

    def json_call(self, prompt: str) -> Optional[dict | list]:
        """Ask the model for JSON. Returns parsed JSON or None on any failure."""
        text = self._generate(prompt, {"response_mime_type": "application/json", "temperature": 0})
        if text is None:
            return None
        try:
            return _parse_json(text)
        except (json.JSONDecodeError, ValueError) as e:
            self.last_error = f"Gemini reply was not valid JSON ({e})"
            return None

    def text_call(self, prompt: str) -> Optional[str]:
        return self._generate(prompt, {"temperature": 0.2})


def _model_order(current: Optional[str], models: list) -> list:
    return ([current] if current else []) + [m for m in models if m != current]


def _is_temporary(msg: str) -> bool:
    return bool(re.search(r"\b(503|500|UNAVAILABLE|overloaded|high demand|try again|timed? ?out|deadline)", msg, re.I))


# ------------------------------------------------------------------ everything else
class OpenAICompatLLM:
    """Any provider that speaks the OpenAI `/chat/completions` API."""

    def __init__(self, provider: str, api_key: Optional[str] = None, model: Optional[str] = None,
                 base_url: Optional[str] = None, timeout: float = 60):
        info = PROVIDERS.get(provider, PROVIDERS["custom"])
        self.provider = provider
        self.provider_name = info["name"]
        self.api_key = _clean(api_key)
        self.base_url = (base_url or info["base"] or "").rstrip("/")
        self.models = [model] if model else list(info["models"])
        self.model_in_use: Optional[str] = None
        self.last_error: Optional[str] = None
        self.timeout = timeout
        self._json_mode = True   # switched off if the endpoint rejects response_format
        if not self.base_url:
            self.last_error = "No base URL: enter the endpoint's base URL (e.g. https://host/v1)."
        elif not self.models:
            self.last_error = "No model name: enter the model to use."

    @property
    def available(self) -> bool:
        needs_key = self.provider not in ("ollama", "custom")
        return bool(self.base_url and self.models and (self.api_key or not needs_key))

    def _post(self, model: str, prompt: str, temperature: float, json_mode: bool) -> str:
        body = {"model": model, "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.provider == "anthropic" and self.api_key:
            headers["x-api-key"] = self.api_key
            headers["anthropic-version"] = "2023-06-01"
        req = urllib.request.Request(f"{self.base_url}/chat/completions",
                                     data=json.dumps(body).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read().decode())
        return data["choices"][0]["message"]["content"] or ""

    def _call(self, prompt: str, temperature: float, want_json: bool) -> Optional[str]:
        if not self.available:
            return None
        for model in _model_order(self.model_in_use, self.models):
            json_mode = want_json and self._json_mode
            try:
                try:
                    out = self._post(model, prompt, temperature, json_mode)
                except urllib.error.HTTPError as e:
                    if json_mode and e.code in (400, 422) and "response_format" in _body(e):
                        self._json_mode = False   # endpoint doesn't support JSON mode; prompt asks for JSON anyway
                        out = self._post(model, prompt, temperature, False)
                    else:
                        raise
                self.model_in_use = model
                self.last_error = None             # the latest call worked: clear old problems
                return out
            except urllib.error.HTTPError as e:
                detail = _body(e)[:200]
                self.last_error = f"{self.provider_name} {model}: HTTP {e.code} {detail}"
                if e.code in (401, 403):
                    self.last_error = f"{self.provider_name} rejected the key (HTTP {e.code}). {detail}"
                    return None        # a different model won't fix a bad key
                if e.code in (500, 502, 503, 504):
                    time.sleep(1.5)
                    try:                           # one quick retry of the same model
                        out = self._post(model, prompt, temperature, json_mode)
                        self.model_in_use, self.last_error = model, None
                        return out
                    except Exception as e2:
                        self.last_error = f"{self.provider_name} {model}: {e2}"
                    continue                       # then fall through to the next model
                if e.code == 429:
                    self.last_error = f"{self.provider_name} rate limit / quota reached (HTTP 429). {detail}"
                    return None
            except Exception as e:     # network down, timeout, bad JSON from server ...
                self.last_error = f"{self.provider_name} {model}: {e}"
                if isinstance(e, urllib.error.URLError):
                    return None        # can't reach the server at all
        return None

    def json_call(self, prompt: str) -> Optional[dict | list]:
        text = self._call(prompt + "\n\nRespond with JSON only.", 0, want_json=True)
        if text is None:
            return None
        try:
            return _parse_json(text)
        except (json.JSONDecodeError, ValueError) as e:
            self.last_error = f"{self.provider_name}: reply was not valid JSON ({e})"
            return None

    def text_call(self, prompt: str) -> Optional[str]:
        return self._call(prompt, 0.2, want_json=False)


def _body(e: urllib.error.HTTPError) -> str:
    """Error body (cached, because the stream can only be read once)."""
    if not hasattr(e, "_mm_body"):
        try:
            e._mm_body = e.read().decode(errors="replace")
        except Exception:
            e._mm_body = ""
    return e._mm_body


def _parse_json(text: str):
    text = text.strip()
    # tolerate ```json fences and chatty text around the JSON
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"[\[{].*[\]}]", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise
