"""One stateless request per judgement for each vendor.

Every call carries only the system prompt and one user message, so each round is
a fresh session by construction.
"""

from __future__ import annotations

import json
import os
import re
import time

import requests

VERDICTS = ("A", "B", "tie", "review")


class JudgeError(RuntimeError):
    """A response that could not be obtained or parsed after all attempts."""


def parse_verdict(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise JudgeError(f"no JSON object in response: {text[:200]!r}")
    try:
        value = json.loads(match.group())
    except json.JSONDecodeError as error:
        raise JudgeError(f"invalid JSON: {error}") from error
    verdict = str(value.get("verdict", "")).strip()
    verdict = verdict.upper() if verdict.upper() in ("A", "B") else verdict.lower()
    if verdict not in VERDICTS:
        raise JudgeError(f"unknown verdict: {verdict!r}")
    return {**value, "verdict": verdict}


def _post(url: str, headers: dict, body: dict) -> dict:
    response = requests.post(url, headers=headers, json=body, timeout=180)
    if not response.ok:
        # The key travels in a header, so the response body is safe to show.
        raise JudgeError(f"HTTP {response.status_code}: {response.text[:300]}")
    return response.json()


def _call_mimo(spec: dict, key: str, system: str, user: str, max_tokens: int) -> tuple[str, dict]:
    raw = _post(
        spec["url"],
        {"api-key": key},
        {
            "model": spec["model"],
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": spec["temperature"],
            "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"},
            "max_completion_tokens": max_tokens,
        },
    )
    return raw["choices"][0]["message"]["content"] or "", raw


def _call_gemini(spec: dict, key: str, system: str, user: str, max_tokens: int) -> tuple[str, dict]:
    raw = _post(
        f"{spec['url']}/{spec['model']}:generateContent",
        {"x-goog-api-key": key},
        {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": spec["temperature"],
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingLevel": spec["thinking_level"]},
            },
        },
    )
    candidates = raw.get("candidates") or []
    if not candidates:
        raise JudgeError(f"no candidate returned: {json.dumps(raw)[:300]}")
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts), raw


def _call_anthropic(spec: dict, key: str, system: str, user: str, max_tokens: int) -> tuple[str, dict]:
    import anthropic

    client = anthropic.Anthropic(api_key=key)
    try:
        message = client.messages.create(
            model=spec["model"],
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            thinking={"type": "between_tools"},
            output_config={"effort": spec["effort"]},
        )
    except anthropic.APIError as error:
        raise JudgeError(str(error)) from error
    raw = message.to_dict()
    if message.stop_reason == "refusal":
        # Recorded as "review"; no fallback model, so the judge identity stays fixed.
        return json.dumps({"verdict": "review", "confidence": "low", "reason": "model refused"}), raw
    return "".join(b.text for b in message.content if b.type == "text"), raw


_PROVIDERS = {"mimo": _call_mimo, "gemini": _call_gemini, "anthropic": _call_anthropic}


class Judge:
    def __init__(self, name: str, spec: dict, max_tokens: int, max_attempts: int) -> None:
        key = os.environ.get(spec["key_variable"])
        if not key:
            raise JudgeError(f"{spec['key_variable']} is not set (see .env.example)")
        self.name, self.spec = name, spec
        self._key, self._max_tokens, self._max_attempts = key, max_tokens, max_attempts
        self._interval = 60 / spec["requests_per_minute"]
        self._last_request = 0.0

    def _wait_for_rate_limit(self) -> None:
        delay = self._last_request + self._interval - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._last_request = time.monotonic()

    def ask(self, system: str, user: str) -> tuple[dict, dict]:
        """Return the parsed verdict and the raw API response."""
        call = _PROVIDERS[self.spec["provider"]]
        for attempt in range(1, self._max_attempts + 1):
            self._wait_for_rate_limit()
            try:
                text, raw = call(self.spec, self._key, system, user, self._max_tokens)
                return parse_verdict(text), raw
            except (JudgeError, requests.RequestException) as error:
                if attempt == self._max_attempts:
                    raise JudgeError(f"{self.name}: {error}") from error
                print(f"{self.name}: attempt {attempt} failed ({str(error)[:150]})", flush=True)
                time.sleep(min(2**attempt, 60))
        raise AssertionError("unreachable")
