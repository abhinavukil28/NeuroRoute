"""Unified model calling wrapper with caching and retries for NeuroRoute."""

import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
import groq
from groq import Groq

from config import FALLBACK_LARGE, TIERS

# Load API keys from .env without ever printing or logging them
load_dotenv()
_GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
_GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Combined tier lookup including the Groq fallback for the large tier
ALL_TIERS = {**TIERS, "large_fallback": FALLBACK_LARGE}

# Create provider clients once at module level, only if the key exists
_gemini_client = (
    genai.Client(api_key=_GEMINI_API_KEY, http_options=genai_types.HttpOptions(api_version="v1beta"))
    if _GEMINI_API_KEY
    else None
)
_groq_client = Groq(api_key=_GROQ_API_KEY) if _GROQ_API_KEY else None

CACHE_DIR = Path("cache")
RETRY_DELAYS_S = [1, 2, 4, 8]


def _make_cache_key(tier: str, model: str, system: str | None, prompt: str, max_tokens: int) -> str:
    """Return an MD5 hex digest for the request parameters."""
    payload = json.dumps(
        {
            "tier": tier,
            "model": model,
            "system": system,
            "prompt": prompt,
            "max_tokens": max_tokens,
        },
        sort_keys=True,
    )
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def _read_cache(cache_path: Path) -> dict | None:
    """Load a cached response dict if it exists, marking cached=True."""
    if not cache_path.exists():
        return None
    with cache_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    data["cached"] = True
    return data


def _write_cache(cache_path: Path, data: dict) -> None:
    """Write response dict to cache atomically via a temporary file."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=CACHE_DIR, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, cache_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _call_gemini(model: str, prompt: str, system: str | None, max_tokens: int) -> tuple[str, int, int, str]:
    """Call Gemini and return (text, in_tokens, out_tokens, finish_reason)."""
    if _gemini_client is None:
        raise RuntimeError(f"Gemini client is not initialized for model '{model}' (missing GEMINI_API_KEY).")

    config = genai_types.GenerateContentConfig(
        temperature=0,
        max_output_tokens=max_tokens,
        system_instruction=system,
    )
    response = _gemini_client.models.generate_content(
        model=model,
        contents=prompt,
        config=config,
    )

    text = response.text or ""
    usage = response.usage_metadata
    in_tokens = (usage.prompt_token_count or 0) if usage else 0
    candidates_tokens = (usage.candidates_token_count or 0) if usage else 0
    thoughts_tokens = (usage.thoughts_token_count or 0) if usage else 0
    out_tokens = candidates_tokens + thoughts_tokens

    finish_reason = "unknown"
    if response.candidates and response.candidates[0].finish_reason is not None:
        fr = response.candidates[0].finish_reason
        finish_reason = getattr(fr, "value", str(fr))

    return text, in_tokens, out_tokens, finish_reason


def _call_groq(model: str, prompt: str, system: str | None, max_tokens: int) -> tuple[str, int, int, str]:
    """Call Groq and return (text, in_tokens, out_tokens, finish_reason)."""
    if _groq_client is None:
        raise RuntimeError(f"Groq client is not initialized for model '{model}' (missing GROQ_API_KEY).")

    messages = []
    if system is not None:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    kwargs = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_completion_tokens": max_tokens,
    }
    if model.startswith("openai/gpt-oss"):
        kwargs["reasoning_effort"] = "low"

    response = _groq_client.chat.completions.create(**kwargs)

    choice = response.choices[0] if response.choices else None
    text = (choice.message.content or "") if choice and choice.message else ""
    finish_reason = (choice.finish_reason or "unknown") if choice else "unknown"

    usage = response.usage
    in_tokens = (usage.prompt_tokens or 0) if usage else 0
    out_tokens = (usage.completion_tokens or 0) if usage else 0

    return text, in_tokens, out_tokens, finish_reason


def _is_hopeless_quota_error(exc: Exception) -> bool:
    """Return True if a 429 error has limit 0 or a retry delay > 60s."""
    msg = str(exc)
    if "limit: 0" in msg:
        return True

    delay_match = re.search(r"'retryDelay'\s*:\s*'(\d+(?:\.\d+)?)s'", msg)
    if delay_match and float(delay_match.group(1)) > 60:
        return True

    prose_match = re.search(r"Please retry in\s+(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s", msg)
    if prose_match:
        hours = float(prose_match.group(1) or 0)
        minutes = float(prose_match.group(2) or 0)
        seconds = float(prose_match.group(3) or 0)
        if hours * 3600 + minutes * 60 + seconds > 60:
            return True

    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is not None:
        retry_after = headers.get("retry-after") or headers.get("Retry-After")
        if retry_after is not None:
            try:
                if float(retry_after) > 60:
                    return True
            except ValueError:
                pass

    return False


def _classify_error(exc: Exception) -> str:
    """Return 'hopeless_quota', 'non_retryable', 'retryable', or 'other' for an API exception."""
    status_code = None
    if isinstance(exc, genai_errors.APIError):
        status_code = exc.code
    elif isinstance(exc, groq.APIStatusError):
        status_code = exc.status_code

    if status_code is not None:
        if status_code in (400, 401, 403, 404):
            return "non_retryable"
        if status_code == 429:
            return "hopeless_quota" if _is_hopeless_quota_error(exc) else "retryable"
        if 500 <= status_code < 600:
            return "retryable"

    if isinstance(exc, (groq.APITimeoutError, groq.APIConnectionError, TimeoutError, ConnectionError)):
        return "retryable"

    err_name = type(exc).__name__
    if "Timeout" in err_name or "Connect" in err_name:
        return "retryable"

    return "other"


def call_model(tier: str, prompt: str, system: str | None = None, max_tokens: int = 4096) -> dict:
    """Call the configured LLM for `tier`, using disk cache and exponential-backoff retries."""
    if tier not in ALL_TIERS:
        valid = ", ".join(ALL_TIERS.keys())
        raise ValueError(f"Unknown tier '{tier}'. Expected one of: {valid}")

    cfg = ALL_TIERS[tier]
    provider = cfg["provider"]
    model = cfg["model"]

    # 1. Check cache first
    cache_key = _make_cache_key(tier, model, system, prompt, max_tokens)
    cache_path = CACHE_DIR / f"{cache_key}.json"
    cached_result = _read_cache(cache_path)
    if cached_result is not None:
        return cached_result

    # 2. Call the provider with retries on transient errors
    caller = _call_gemini if provider == "gemini" else _call_groq
    last_error: Exception | None = None

    for attempt in range(len(RETRY_DELAYS_S) + 1):
        try:
            start = time.perf_counter()
            text, in_tokens, out_tokens, finish_reason = caller(model, prompt, system, max_tokens)
            latency_s = time.perf_counter() - start
            break
        except Exception as exc:
            last_error = exc
            kind = _classify_error(exc)
            if kind == "hopeless_quota":
                raise RuntimeError(
                    f"Tier '{tier}' (model '{model}'): quota not available on this key (free tier limit 0 or long reset)"
                ) from exc
            if kind == "non_retryable":
                raise RuntimeError(f"Request failed for tier '{tier}' (model '{model}'): {exc}") from exc
            if kind == "retryable" and attempt < len(RETRY_DELAYS_S):
                time.sleep(RETRY_DELAYS_S[attempt])
                continue
            if kind == "other":
                raise RuntimeError(f"Request failed for tier '{tier}' (model '{model}'): {exc}") from exc
    else:
        raise RuntimeError(f"All retries failed for tier '{tier}': {last_error}") from last_error

    # Guard in case loop exited after final retryable failure
    if last_error is not None and "latency_s" not in locals():
        raise RuntimeError(f"All retries failed for tier '{tier}': {last_error}") from last_error

    # 3. Reject empty responses without caching
    if not text.strip():
        raise RuntimeError(
            f"Empty response from tier '{tier}' (model '{model}'), "
            f"finish_reason={finish_reason}. The token limit (max_tokens={max_tokens}) may be too low."
        )

    # 4. Compute cost and build result dict
    cost_usd = (in_tokens * cfg["in_price"] + out_tokens * cfg["out_price"]) / 1_000_000
    result = {
        "text": text,
        "latency_s": latency_s,
        "in_tokens": in_tokens,
        "out_tokens": out_tokens,
        "cost_usd": cost_usd,
        "tier": tier,
        "model": model,
        "finish_reason": finish_reason,
        "cached": False,
    }

    # 5. Save to cache safely
    _write_cache(cache_path, result)
    return result
