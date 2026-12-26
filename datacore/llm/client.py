# datacore/llm/client.py

import os
import re
import json
import time
import random
import threading
import concurrent.futures as _cf
import openai as _openai
from openai import OpenAI, APITimeoutError, APIConnectionError
from datacore.config.settings import config
from typing import Optional, Dict, Any, Union, Callable, List, TypeVar


# Errors that are worth retrying (transient / recoverable)
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

# Transport-layer timeout/connection exceptions from whichever HTTP client
# library is installed (httpx2 in openai>=3, httpx in openai<3).
_TRANSPORT_RETRYABLE_ERRORS: tuple = ()
for _http_mod_name in ("httpx2", "httpx"):
    try:
        _http_mod = __import__(_http_mod_name)
        _TRANSPORT_RETRYABLE_ERRORS += (
            _http_mod.TimeoutException,
            _http_mod.ConnectError,
            _http_mod.RemoteProtocolError,
        )
    except ImportError:
        pass


def _build_timeout(timeout: float, connect: float = 10.0) -> Any:
    """Return a granular Timeout matching the installed openai SDK's HTTP library."""
    sdk_timeout_cls = getattr(_openai, "Timeout", None)
    if sdk_timeout_cls is not None:
        return sdk_timeout_cls(timeout, connect=connect)
    for mod_name in ("httpx2", "httpx"):
        try:
            mod = __import__(mod_name)
            return mod.Timeout(timeout, connect=connect)
        except ImportError:
            continue
    return timeout

# Default number of in-flight LLM requests for run_concurrent() when a tool
# doesn't specify its own LLM_CONCURRENCY config value. Kept conservative —
# high enough to meaningfully use continuous-batching local servers (vLLM/
# SGLang) without immediately exhausting a hosted API's rate limit.
DEFAULT_LLM_CONCURRENCY = int(os.getenv("LLM_CONCURRENCY", "8"))

# Extra body flags to suppress chain-of-thought on hybrid reasoning models
# (Qwen3/4, Gemma 4, DeepSeek, etc.) for short deterministic tasks like scoring.
# Covers both top-level `enable_thinking` (LM Studio / some routers) and
# `chat_template_kwargs.enable_thinking` (llama.cpp llama-server, vLLM, SGLang).
NO_THINK_EXTRA_BODY: Dict[str, Any] = {
    "enable_thinking": False,
    "chat_template_kwargs": {"enable_thinking": False},
}

T = TypeVar("T")
R = TypeVar("R")


class LLMAPIError(ValueError):
    """Raised when the API returns an error payload instead of a valid completion."""
    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code

def _extract_bare_value(raw: str, schema: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Best-effort recovery for a single-field schema when the model answered
    in free text instead of JSON (e.g. "**Rating: 0.8**" or just "0.95").

    Only applies when *schema* has exactly one property — with more than one
    field there's no reliable way to guess which bare value maps to which
    key, so this intentionally returns None rather than guessing wrong.
    """
    props = schema.get("properties", {})
    if len(props) != 1:
        return None
    (key, spec), = props.items()
    field_type = spec.get("type")

    if field_type in ("number", "integer"):
        match = re.search(r"[-+]?\d*\.\d+|[-+]?\d+", raw)
        if not match:
            return None
        try:
            value = float(match.group())
            return {key: int(value) if field_type == "integer" else value}
        except ValueError:
            return None

    if field_type == "boolean":
        lowered = raw.strip().lower()
        if "true" in lowered:
            return {key: True}
        if "false" in lowered:
            return {key: False}
        return None

    if field_type == "string":
        stripped = raw.strip()
        return {key: stripped} if stripped else None

    return None


def _extract_structured(raw: str, schema: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Extract a JSON object matching *schema* from a raw LLM response.

    Strips completed ``<think>...</think>`` blocks and discards everything from
    an unclosed ``<think>`` tag onward so truncated reasoning prose never leaks
    stray numbers into the fallback parser.
    """
    if not raw:
        return None
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw).strip()
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>", 1)[0].strip()
    if not cleaned:
        return None

    # json.loads succeeds on a bare "0.95" or "true" too — those are valid
    # JSON *values*, just not the object the schema promises. Only accept
    # a dict here; anything else falls through to the bare-value fallback.
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    for snippet in reversed(re.findall(r"\{[^{}]*\}", cleaned)):
        try:
            parsed = json.loads(snippet)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    return _extract_bare_value(cleaned, schema)


def _is_retryable(exc: Exception) -> bool:
    """Return True for transient errors that should trigger a retry."""
    msg = str(exc).lower()
    # OpenAI SDK timeout / connection errors (raised when httpx times out under the hood)
    if isinstance(exc, (APITimeoutError, APIConnectionError)):
        return True
    # Transport-layer timeouts (httpx2 / httpx, in case they leak through directly)
    if _TRANSPORT_RETRYABLE_ERRORS and isinstance(exc, _TRANSPORT_RETRYABLE_ERRORS):
        return True
    # OpenAI API errors carry a status_code attribute
    status = getattr(exc, "status_code", None)
    if status in _RETRYABLE_STATUS_CODES:
        return True
    # Rate-limit signals embedded in message text
    if "rate limit" in msg or "too many requests" in msg:
        return True
    if "timeout" in msg or "timed out" in msg:
        return True
    if "connection" in msg and ("reset" in msg or "refused" in msg or "error" in msg):
        return True
    return False


class LLMClient:
    """Unified LLM client using OpenAI SDK.

    v2 additions
    ------------
    * Automatic retry with exponential backoff on transient errors (timeouts,
      rate limits, 5xx).  ``max_retries`` defaults to 3; set to 0 to disable.
    * Cumulative token-usage counters accessible via ``get_usage_stats()``.
      These are populated from the API's usage object on non-streaming calls.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        default_model: Optional[str] = None,
        default_temperature: float = 0.7,
        default_max_tokens: int = 6000,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        retry_base_delay: float = 1.0,
    ):
        # Allow env overrides so users on slow/loaded machines can extend timeouts
        # and retries without code changes.
        if timeout is None:
            timeout = float(os.getenv("LLM_TIMEOUT", "120"))
        if max_retries is None:
            max_retries = int(os.getenv("LLM_MAX_RETRIES", "3"))
        self.base_url = base_url if base_url is not None else config.LLM_BASE_URL
        self.api_key = api_key if api_key is not None else config.LLM_API_KEY

        # The OpenAI client treats an empty string as an invalid key.
        if self.api_key == "":
            self.api_key = None

        self.default_model = default_model
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay

        # Cumulative token counters (populated from non-streaming responses).
        # Guarded by a lock since run_concurrent() calls this client from
        # multiple worker threads — without it, concurrent += updates can
        # race and silently under-count.
        self._usage_lock = threading.Lock()
        self._total_prompt_tokens: int = 0
        self._total_completion_tokens: int = 0
        self._total_calls: int = 0

        self.client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=_build_timeout(timeout, connect=10.0),
        )

        if self.api_key and len(self.api_key) >= 12:
            key_display = f"{self.api_key[:4]}...{self.api_key[-8:]}"
        elif self.api_key:
            key_display = f"({len(self.api_key)} chars)"
        else:
            key_display = repr(self.api_key)
        print(f"[LLM] init base_url={self.client.base_url} key={key_display} model={self.default_model}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def call(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        model: Optional[str] = None,
        return_dict: bool = False,
        stream: bool = False,
        extra_body: Optional[Dict[str, Any]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        allow_reasoning_fallback: bool = True,
    ) -> Union[str, Dict[str, Any]]:
        """Make an LLM call with automatic retry on transient errors.

        Parameters
        ----------
        prompt:
            User prompt text.
        system_prompt:
            Optional system prompt.
        temperature:
            Overrides ``default_temperature`` for this call.
        max_tokens:
            Overrides ``default_max_tokens`` for this call.
        top_p:
            Optional top-p sampling parameter.
        model:
            Overrides ``default_model`` for this call.
        return_dict:
            If ``True``, return a dict with keys ``response``, ``model``,
            ``prompt_tokens``, ``completion_tokens`` instead of a plain string.
        stream:
            If ``True``, stream the response (no token counts available).
        extra_body:
            Extra fields forwarded to the API (e.g. ``enable_thinking``).
        response_format:
            Optional OpenAI-style ``response_format`` dict (e.g.
            ``{"type": "json_schema", "json_schema": {...}}``) requesting
            schema-constrained output. Prefer ``call_structured()`` below
            unless you need the raw string back yourself.

        Returns
        -------
        str or dict
            Response text, or dict when ``return_dict=True``.
        """
        temperature = temperature if temperature is not None else self.default_temperature
        max_tokens = max_tokens or self.default_max_tokens
        model = model or self.default_model

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        kwargs: Dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if model is not None:
            kwargs["model"] = model
        if top_p is not None:
            kwargs["top_p"] = top_p
        if extra_body is not None:
            kwargs["extra_body"] = extra_body
        if response_format is not None:
            kwargs["response_format"] = response_format

        attempt = 0
        last_exc: Optional[Exception] = None

        while attempt <= self.max_retries:
            try:
                if stream:
                    result = self._call_stream(kwargs, model)
                    if return_dict:
                        return result
                    return result["response"]
                else:
                    result = self._call_blocking(
                        kwargs, model, allow_reasoning_fallback=allow_reasoning_fallback
                    )
                    if return_dict:
                        return result
                    return result["response"]

            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries and _is_retryable(exc):
                    # Jittered exponential back-off: base * 2^attempt ± 10 %
                    delay = self.retry_base_delay * (2 ** attempt)
                    delay *= random.uniform(0.9, 1.1)
                    print(
                        f"  [LLM] Attempt {attempt + 1}/{self.max_retries + 1} failed "
                        f"({type(exc).__name__}: {str(exc)[:100]}). "
                        f"Retrying in {delay:.1f}s…",
                        flush=True,
                    )
                    time.sleep(delay)
                    attempt += 1
                    continue
                # Non-retryable or exhausted retries
                print(f"  [LLM] API call failed after {attempt + 1} attempt(s): {type(exc).__name__}: {exc}")
                raise

        # Should be unreachable, but satisfies type-checkers
        raise last_exc  # type: ignore[misc]

    def call_structured(
        self,
        prompt: str,
        schema: Dict[str, Any],
        schema_name: str = "response",
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Call the LLM requesting JSON matching *schema* (a JSON Schema dict).

        Not every OpenAI-compatible endpoint honors ``response_format=json_schema``
        (some routers/free-tier models silently ignore it and answer in plain
        prose instead of erroring), so this asks for the JSON shape **in the
        prompt text itself** as well — that's what makes the parsing below
        actually work when a provider drops the ``response_format`` hint on
        the floor rather than rejecting it outright.

        Parsing falls through three levels of tolerance before giving up:
        1. Direct ``json.loads`` of the response.
        2. Best-effort ``{...}`` extraction (handles a JSON blob wrapped in
           markdown fences or trailing commentary).
        3. For single-field schemas, a bare-value regex fallback (e.g. a
           model that answers "**Rating: 0.8**" or "0.95" instead of JSON) —
           this restores the robustness the old plain-regex-parsing code had
           for exactly this failure mode, which pure JSON extraction lost.
        A second, response_format-free call is only made if the first
        response couldn't be salvaged by any of the above.

        Raises
        ------
        LLMAPIError
            If no usable value could be recovered from either attempt.
        """
        schema_instruction = (
            "\n\nRespond with ONLY a single JSON object matching this schema — "
            "no other text, no markdown code fences, no explanation:\n"
            + json.dumps(schema)
        )
        full_prompt = prompt + schema_instruction

        response_format = {
            "type": "json_schema",
            "json_schema": {"name": schema_name, "schema": schema, "strict": True},
        }

        raw = None
        raw2 = None
        try:
            raw = self.call(
                prompt=full_prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body=extra_body,
                response_format=response_format,
                allow_reasoning_fallback=False,
            )
            result = _extract_structured(raw, schema)
            if result is not None:
                return result
        except Exception as exc:
            print(
                f"  [LLM] Structured call failed ({type(exc).__name__}: {str(exc)[:100]}); "
                f"falling back to unstructured call."
            )

        attempt2_failed = False
        try:
            raw2 = self.call(
                prompt=full_prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body=extra_body,
                allow_reasoning_fallback=False,
            )
            result = _extract_structured(raw2, schema)
            if result is not None:
                return result
        except Exception as exc:
            attempt2_failed = True
            if extra_body is None:
                raise
            print(
                f"  [LLM] Unstructured call with extra_body failed "
                f"({type(exc).__name__}: {str(exc)[:100]}); retrying without extra_body."
            )

        if attempt2_failed and extra_body is not None:
            raw2 = self.call(
                prompt=full_prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body=None,
                allow_reasoning_fallback=False,
            )
            result = _extract_structured(raw2, schema)
            if result is not None:
                return result

        raise LLMAPIError(
            f"Could not extract valid JSON from response: {(raw2 or raw or '')[:200]!r}"
        )

    def get_usage_stats(self) -> Dict[str, int]:
        """Return cumulative token usage since this client was created.

        Only populated for non-streaming calls (streaming responses don't
        expose usage in the OpenAI SDK's chunk stream by default).

        Returns
        -------
        dict with keys:
            ``prompt_tokens``, ``completion_tokens``, ``total_tokens``, ``calls``
        """
        with self._usage_lock:
            return {
                "prompt_tokens": self._total_prompt_tokens,
                "completion_tokens": self._total_completion_tokens,
                "total_tokens": self._total_prompt_tokens + self._total_completion_tokens,
                "calls": self._total_calls,
            }

    def list_models(self):
        """List available models synchronously."""
        models_response = self.client.models.list()
        return [model.id for model in models_response.data]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _call_blocking(
        self,
        kwargs: dict,
        model: Optional[str],
        allow_reasoning_fallback: bool = True,
    ) -> dict:
        """Execute a single non-streaming API call and update usage counters."""
        completion_obj = self.client.chat.completions.create(**kwargs)
        if completion_obj is None or not completion_obj.choices:
            error = getattr(completion_obj, "error", None) if completion_obj is not None else None
            status_code = error.get("code") if isinstance(error, dict) else None
            raise LLMAPIError(f"Invalid response from LLM API: {completion_obj}", status_code=status_code)

        msg = completion_obj.choices[0].message
        content = (msg.content or "").strip("\n")

        # Some models expose thinking via <|channel>thought special tokens in content
        # rather than <think> tags. Normalise to <think>...</think> so downstream
        # include_reasoning logic works uniformly. If no closing tag (thinking hit
        # max_tokens with no actual answer), the block becomes empty and falls through
        # to reasoning_content below.
        if "<|channel>" in content:
            content = re.sub(
                r"<\|channel\>thought([\s\S]*?)(?=<\|channel\>|$)",
                lambda m: f"<think>{m.group(1).strip()}</think>\n" if m.group(1).strip() else "",
                content,
            )
            content = re.sub(r"<\|channel\>[^\n]*\n?", "", content)
            content = content.strip()

        # Thinking models (Qwen3, DeepSeek-R1) may return empty content with the
        # actual response inside reasoning_content when content is exhausted.
        if not content and allow_reasoning_fallback:
            content = (getattr(msg, "reasoning_content", None) or "").strip("\n")

        model_name = completion_obj.model

        # Update cumulative counters when usage info is available
        usage = getattr(completion_obj, "usage", None)
        with self._usage_lock:
            self._total_calls += 1
            if usage is not None:
                self._total_prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
                self._total_completion_tokens += getattr(usage, "completion_tokens", 0) or 0

        prompt_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
        completion_tokens = getattr(usage, "completion_tokens", 0) if usage else 0

        return {
            "response": content,
            "model": model_name,
            "prompt_tokens": prompt_tokens or 0,
            "completion_tokens": completion_tokens or 0,
        }

    def _call_stream(self, kwargs: dict, model: Optional[str]) -> dict:
        """Execute a single streaming API call."""
        completion_stream = self.client.chat.completions.create(**kwargs, stream=True)
        full_response = ""
        for chunk in completion_stream:
            content = chunk.choices[0].delta.content or ""
            full_response += content
            print(".", end="", flush=True)

        model_name = model or self.default_model
        with self._usage_lock:
            self._total_calls += 1
        return {
            "response": full_response,
            "model": model_name,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }


# ---------------------------------------------------------------------------
# Global singleton + convenience wrapper
# ---------------------------------------------------------------------------

llm_model_from_env = os.getenv("LLM_MODEL_NAME") or os.getenv("LLM_MODEL")

llm_client = LLMClient(default_model=llm_model_from_env)


def run_concurrent(
    items: List[T],
    worker_fn: Callable[[T], R],
    max_workers: Optional[int] = None,
    on_result: Optional[Callable[[int, T, R], None]] = None,
) -> List[R]:
    """Run ``worker_fn(item)`` for each item using a bounded thread pool.

    Threads (not asyncio) are the right primitive here: the ``openai`` SDK
    client is synchronous/blocking under the hood, so a thread pool is what
    actually gets concurrent requests in flight. This is the shared
    replacement for every tool's ``for item in items: call_llm(...)`` loop.

    Results are returned in the **original** order of *items*, regardless of
    completion order, so callers can zip them back against their inputs.

    ``on_result(index, item, result)``, if given, is invoked once per
    completed item **from the calling thread** (inside the ``as_completed``
    loop) — never from a worker thread. That makes it the safe place to do
    shared-state mutation that would otherwise need a lock: checkpointing,
    appending to a shared list, progress reporting, print statements tied to
    a running counter, etc. ``worker_fn`` itself should stay to pure
    request/response work and should catch its own recoverable errors (a
    failure that escapes ``worker_fn`` propagates out of ``run_concurrent``
    once its future is awaited, same as an uncaught exception would in a
    sequential loop).

    ``max_workers`` falls back to ``LLM_CONCURRENCY`` (default 8) and is
    clamped to ``len(items)``. Pass ``max_workers=1`` to force strictly
    sequential execution (e.g. for debugging or a provider that can't handle
    concurrent requests).
    """
    if not items:
        return []

    workers = max_workers if max_workers is not None else DEFAULT_LLM_CONCURRENCY
    workers = max(1, min(int(workers), len(items)))

    results: List[Optional[R]] = [None] * len(items)

    if workers == 1:
        for i, item in enumerate(items):
            result = worker_fn(item)
            results[i] = result
            if on_result:
                on_result(i, item, result)
        return results  # type: ignore[return-value]

    with _cf.ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_index = {executor.submit(worker_fn, item): i for i, item in enumerate(items)}
        for future in _cf.as_completed(future_to_index):
            i = future_to_index[future]
            result = future.result()
            results[i] = result
            if on_result:
                on_result(i, items[i], result)

    return results  # type: ignore[return-value]


def call_llm(
    prompt: str,
    system_prompt: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 6000,
    top_p: Optional[float] = None,
    client: Optional[LLMClient] = None,
    **kwargs,
) -> str:
    """Quick LLM call using the global default client (or a provided one)."""
    if client is None:
        client = llm_client
    return client.call(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
        **kwargs,
    )
