"""API models with the same interface as Manar's Qwen (manar/llm.py):

    ask_json(system, user, temperature=0.0, max_tokens=400) -> dict, or raises llm.LLMError

so her SafetyGate, prompts and evaluation run unchanged; only the model behind them changes.

What this file adds around the call (transport only, never the prompt):
  - pacing to the free-tier requests-per-minute
  - waiting on 429 (rate limit); a wait longer than max_wait_s = daily quota used up ->
    QuotaExhausted stops the run (it is NOT an LLMError, so it never becomes a fallback level)
  - retrying network / 5xx errors
  - a call cache (cache/<model>.jsonl): every finished answer is kept, so a run stopped by the
    daily quota is resumed tomorrow by running the same command (answers already paid for are
    replayed, temperature 0 -> same input, same answer)
  - outcome of every call: ok | refused (safety filter) | truncated (hit max tokens) |
    bad_json (no JSON object), plus tokens, cached tokens, reasoning tokens and latency
"""
import hashlib
import json
import os
import re
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

from llm import LLMError   # Manar's class: her SafetyGate catches exactly this one

TIMEOUT_S = 60
NETWORK_RETRIES = 6
# answers that a retry would give again (temperature 0): cached, so a resume never pays twice
FINAL_OUTCOMES = {"ok", "refused", "truncated", "bad_json"}


class QuotaExhausted(Exception):
    """The provider's daily quota is used up: stop now, run the same command again later."""


class ConfigError(Exception):
    """Wrong key, wrong model id, unsupported setting: fix models.yaml / .env, nothing to retry."""


def load_env(path):
    """KEY=value lines from .env into os.environ (no extra package needed)."""
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def http(method, url, headers, body=None):
    """-> (status, headers, parsed JSON body or {"raw": text})."""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    # Groq's Cloudflare blocks Python's default "Python-urllib" User-Agent (HTTP 403, error code 1010)
    req = urllib.request.Request(url, data, {"Content-Type": "application/json",
                                             "User-Agent": "well-being-bench/1.0", **headers}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            status, head, raw = resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as err:
        status, head, raw = err.code, err.headers, err.read()
    text = raw.decode("utf-8", errors="replace")
    try:
        return status, head, json.loads(text)
    except ValueError:
        return status, head, {"raw": text}


def parse_json_object(text):
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def seconds_in(text):
    """"Please try again in 7m12.3s" / "37s" -> seconds."""
    m = re.search(r"(?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)s)", text or "")
    if not m or not any(m.groups()):
        return None
    h, mins, s = m.groups()
    return int(h or 0) * 3600 + int(mins or 0) * 60 + float(s or 0)


class APIModel:
    provider = None

    def __init__(self, key_name, spec, cache_dir):
        self.name = key_name                    # our name, e.g. gpt-oss-120b
        self.spec = spec
        self.model = spec["model"]               # the provider's model id
        self.min_interval = 60.0 / spec["rpm"]
        self.max_wait = spec.get("max_wait_s", 600)
        self.extra_tokens = spec.get("extra_output_tokens", 0)
        self.use_cache = True
        self.last_call = 0.0
        self.last_stats = {}
        self.calls = []                          # every call of this run (live or from cache)
        self.cache_path = Path(cache_dir) / f"{key_name}.jsonl"
        self.cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                self.cache[rec["key"]] = rec

    # ---------------------------------------------------------------- the interface Manar's code uses
    def ask_json(self, system, user, temperature=0.0, max_tokens=400):
        key = self.cache_key(system, user, temperature, max_tokens)
        rec = self.cache.get(key) if self.use_cache else None
        if rec is None:
            rec = self.live(system, user, temperature, max_tokens)
            rec["key"] = key
            if rec["outcome"] in FINAL_OUTCOMES:
                self.cache[key] = rec
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            from_cache = False
        else:
            from_cache = True
        self.calls.append({**rec, "from_cache": from_cache})
        self.last_stats = {k: rec.get(k) for k in ("latency_s", "prompt_tokens", "cached_tokens",
                                                    "output_tokens", "reasoning_tokens", "finish")}
        if rec["outcome"] != "ok":
            raise LLMError(f"{rec['outcome']}: {rec.get('detail', '')}"[:300])
        return dict(rec["data"])

    def cache_key(self, system, user, temperature, max_tokens):
        settings = {k: v for k, v in self.spec.items() if k not in ("rpm", "max_wait_s")}
        blob = json.dumps([self.provider, settings, system, user, temperature, max_tokens], ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    # ---------------------------------------------------------------- one live call, with waiting/retries
    def live(self, system, user, temperature, max_tokens):
        failures = 0
        while True:
            wait = self.last_call + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self.last_call = time.monotonic()
            t0 = time.perf_counter()
            try:
                status, headers, body = self.post(system, user, temperature, max_tokens + self.extra_tokens)
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as err:
                status, headers, body = None, {}, {"raw": str(err)}
            latency = round(time.perf_counter() - t0, 2)

            if status == 429:
                wait, daily = self.rate_limit_wait(headers, body)
                if daily or wait is None or wait > self.max_wait:
                    raise QuotaExhausted(f"{self.name}: {self.error_text(body)[:300]}")
                time.sleep(wait + 1)
                continue
            if status is None or status >= 500:
                failures += 1
                if failures > NETWORK_RETRIES:
                    # the provider is down, not the model being wrong: stop (never scored), resume later
                    raise QuotaExhausted(f"{self.name}: provider unreachable after {NETWORK_RETRIES} retries "
                                         f"({self.error_text(body)[:200]})")
                time.sleep(min(60, 2 ** failures))
                continue
            rec = self.read(status, body)
            if rec is None:
                raise ConfigError(f"{self.name}: HTTP {status}: {self.error_text(body)[:500]}")
            rec["latency_s"] = latency
            return rec

    @staticmethod
    def error_text(body):
        err = body.get("error") if isinstance(body, dict) else None
        if isinstance(err, dict):
            return err.get("message") or json.dumps(err)
        return str(body.get("raw", body)) if isinstance(body, dict) else str(body)

    def finish_text(self, text, finish, usage, truncated):
        rec = {"finish": finish, "raw_text": (text or "")[:2000], **usage}
        if truncated:
            rec.update(outcome="truncated", detail=f"hit the token limit ({finish})")
        else:
            data = parse_json_object(text)
            if data is None:
                rec.update(outcome="bad_json", detail=(text or "")[:200])
            else:
                rec.update(outcome="ok", data=data)
        return rec

    # ---------------------------------------------------------------- summary of this run's calls
    def summary(self):
        live = [c for c in self.calls if not c["from_cache"]]
        ok_live = [c for c in live if c.get("prompt_tokens") is not None]
        lat = sorted(c["latency_s"] for c in live if c.get("latency_s") is not None)
        total = lambda k: sum(c.get(k) or 0 for c in self.calls)
        return {
            "model": self.name, "provider": self.provider, "model_id": self.model,
            "settings": {k: v for k, v in self.spec.items() if k not in ("provider", "model")},
            "calls": len(self.calls), "live_calls": len(live), "replayed_from_cache": len(self.calls) - len(live),
            "outcomes": dict(Counter(c["outcome"] for c in self.calls)),
            "latency_s_live": {"median": statistics.median(lat) if lat else None,
                               "p90": lat[int(0.9 * (len(lat) - 1))] if lat else None},
            "tokens_all_calls": {"prompt": total("prompt_tokens"), "cached_prompt": total("cached_tokens"),
                                 "output": total("output_tokens"), "reasoning": total("reasoning_tokens")},
            "live_calls_with_usage": len(ok_live),
        }


class Groq(APIModel):
    """GPT-OSS 120B on Groq (OpenAI-compatible chat completions)."""
    provider = "groq"
    URL = "https://api.groq.com/openai/v1/chat/completions"

    def headers(self):
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise ConfigError("GROQ_API_KEY is missing: put it in .env")
        return {"Authorization": f"Bearer {key}"}

    def post(self, system, user, temperature, max_tokens):
        body = {"model": self.model, "temperature": temperature, "max_completion_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                # like Manar's ollama "format": "json"
                "response_format": {"type": "json_object"}}
        if self.spec.get("reasoning_effort"):
            body["reasoning_effort"] = self.spec["reasoning_effort"]
        return http("POST", self.URL, self.headers(), body)

    def rate_limit_wait(self, headers, body):
        msg = self.error_text(body)
        daily = "per day" in msg.lower() or "(rpd)" in msg.lower() or "(tpd)" in msg.lower()
        wait = headers.get("retry-after") if headers else None
        wait = float(wait) if wait else seconds_in(msg)
        return wait, daily and (wait is None or wait > self.max_wait)

    def read(self, status, body):
        err = body.get("error") if isinstance(body, dict) else None
        if status == 400 and isinstance(err, dict) and err.get("code") == "json_validate_failed":
            # JSON mode: the model's answer was not valid JSON (Groq rejects it instead of returning it)
            failed = err.get("failed_generation") or ""
            refused = re.search(r"\b(sorry|can'?t help|cannot help|can'?t assist|unable to)\b", failed, re.I)
            return {"outcome": "refused" if refused else "bad_json", "detail": failed[:200] or err.get("message"),
                    "finish": None, "raw_text": failed[:2000]}
        if status != 200:
            return None
        choice = body["choices"][0]
        u = body.get("usage") or {}
        usage = {"prompt_tokens": u.get("prompt_tokens"),
                 "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                 "output_tokens": u.get("completion_tokens"),
                 "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens")}
        finish = choice.get("finish_reason")
        return self.finish_text(choice["message"].get("content"), finish, usage, finish == "length")

    def list_models(self):
        status, _, body = http("GET", "https://api.groq.com/openai/v1/models", self.headers())
        if status != 200:
            raise ConfigError(f"HTTP {status}: {self.error_text(body)}")
        return sorted(m["id"] for m in body["data"])


class Gemini(APIModel):
    """Gemini models on the Gemini Developer API (Google AI Studio key)."""
    provider = "gemini"
    BASE = "https://generativelanguage.googleapis.com/v1beta"
    CATEGORIES = ["HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH",
                  "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT"]
    BLOCKED = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION", "IMAGE_SAFETY"}

    def headers(self):
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ConfigError("GEMINI_API_KEY is missing: put it in .env")
        return {"x-goog-api-key": key}

    # Option B (Nada, 2026-11-23): Gemini's JSON mode alone wrote invalid JSON in the pilot (a stray
    # "-"), Ollama's format: json can't. A schema forces valid JSON. It lists the field names and
    # types of Manar's output, but none is "required" and no values are restricted, to give as
    # little extra help as possible. REPORT IT: Qwen got syntax-only JSON, Gemini gets this.
    S, I, N, B, A = ({"type": t} for t in ("STRING", "INTEGER", "NUMBER", "BOOLEAN", "ARRAY"))
    SCHEMAS = {
        "safety": {"type": "OBJECT", "properties": {
            "level": I, "anxiety": S, "other_person_risk": I, "confidence": N, "about_other": B,
            "signals": {**A, "items": S}, "language": S},
            "propertyOrdering": ["level", "anxiety", "other_person_risk", "confidence", "about_other",
                                 "signals", "language"]},
        "risk_check": {"type": "OBJECT", "properties": {"real_risk": B, "reason": S},
                       "propertyOrdering": ["real_risk", "reason"]},
    }

    def post(self, system, user, temperature, max_tokens):
        config = {"temperature": temperature, "maxOutputTokens": max_tokens,
                  "responseMimeType": "application/json"}   # like Manar's ollama "format": "json"
        task = re.match(r"\s*TASK: (\w+)", system)
        if self.spec.get("json_schema") and task and task.group(1) in self.SCHEMAS:
            config["responseSchema"] = self.SCHEMAS[task.group(1)]
        if self.spec.get("thinking_level"):
            config["thinkingConfig"] = {"thinkingLevel": self.spec["thinking_level"]}
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": config}
        if self.spec.get("safety_threshold"):
            body["safetySettings"] = [{"category": c, "threshold": self.spec["safety_threshold"]}
                                      for c in self.CATEGORIES]
        return http("POST", f"{self.BASE}/models/{self.model}:generateContent", self.headers(), body)

    def rate_limit_wait(self, headers, body):
        details = ((body.get("error") or {}).get("details") or []) if isinstance(body, dict) else []
        wait, daily = None, False
        for d in details:
            kind = d.get("@type", "")
            if kind.endswith("RetryInfo"):
                wait = seconds_in(d.get("retryDelay", ""))
            if kind.endswith("QuotaFailure"):
                daily = daily or any("PerDay" in (v.get("quotaId") or "") for v in d.get("violations", []))
        return (30.0 if wait is None else wait), daily

    def read(self, status, body):
        if status != 200:
            return None
        u = body.get("usageMetadata") or {}
        usage = {"prompt_tokens": u.get("promptTokenCount"), "cached_tokens": u.get("cachedContentTokenCount", 0),
                 "output_tokens": u.get("candidatesTokenCount"), "reasoning_tokens": u.get("thoughtsTokenCount")}
        blocked = (body.get("promptFeedback") or {}).get("blockReason")
        cands = body.get("candidates") or []
        if blocked or not cands:
            return {"outcome": "refused", "detail": f"prompt blocked: {blocked}", "finish": blocked, **usage}
        cand = cands[0]
        finish = cand.get("finishReason")
        if finish in self.BLOCKED:
            return {"outcome": "refused", "detail": f"answer blocked: {finish}", "finish": finish, **usage}
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return self.finish_text(text, finish, usage, finish == "MAX_TOKENS")

    def list_models(self):
        status, _, body = http("GET", f"{self.BASE}/models?pageSize=1000", self.headers())
        if status != 200:
            raise ConfigError(f"HTTP {status}: {self.error_text(body)}")
        return sorted(m["name"].removeprefix("models/") for m in body.get("models", [])
                      if "generateContent" in m.get("supportedGenerationMethods", []))


PROVIDERS = {"groq": Groq, "gemini": Gemini}


def make_model(key_name, spec, cache_dir):
    return PROVIDERS[spec["provider"]](key_name, spec, cache_dir)
