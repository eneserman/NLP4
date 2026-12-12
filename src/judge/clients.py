"""One stateless request per judgement for each vendor.

Every call carries only the system prompt and one user message, so each round is
a fresh session by construction.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

import requests

VERDICTS = ("A", "B", "tie", "review")


class JudgeError(RuntimeError):
    """A response that could not be obtained or parsed after all attempts."""


def parse_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise JudgeError(f"no JSON object in response: {text[:200]!r}")
    try:
        return json.loads(match.group())
    except json.JSONDecodeError as error:
        raise JudgeError(f"invalid JSON: {error}") from error


def parse_verdict(text: str) -> dict:
    value = parse_json(text)
    verdict = str(value.get("verdict", "")).strip()
    verdict = verdict.upper() if verdict.upper() in ("A", "B") else verdict.lower()
    if verdict not in VERDICTS:
        raise JudgeError(f"unknown verdict: {verdict!r}")
    return {**value, "verdict": verdict}


def _refused() -> str:
    """A refusal is recorded as "review"; there is no fallback model."""
    return json.dumps({"verdict": "review", "confidence": "low", "reason": "model refused"})


def _post(url: str, headers: dict, body: dict) -> dict:
    response = requests.post(url, headers=headers, json=body, timeout=180)
    if not response.ok:
        # The key travels in a header, so the response body is safe to show.
        quota = re.search(r'"quotaId": *"([^"]+)"', response.text)
        detail = f" quota {quota.group(1)}" if quota else ""
        raise JudgeError(f"HTTP {response.status_code}{detail}: {response.text[:300]}")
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
    content = raw["choices"][0]["message"]["content"] or ""
    # The provider's content filter answers with plain text instead of JSON.
    if content.startswith("The request was rejected because it was considered high risk"):
        return _refused(), raw
    return content, raw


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


def _claude_executable() -> str:
    found = shutil.which("claude")
    if not found:
        raise JudgeError("the Claude Code CLI is not installed")
    # On Windows the npm launcher is a batch file, which would cut a multi-line argument.
    native = Path(found).parent / "node_modules/@anthropic-ai/claude-code/bin/claude.exe"
    return str(native) if native.exists() else found


def _call_claude_cli(spec: dict, key: str, system: str, user: str, max_tokens: int) -> tuple[str, dict]:
    """One non-interactive Claude Code session without tools, settings or project files.

    The session starts in an empty directory, so it cannot see the repository, the
    A/B mapping or any earlier judgement.
    """
    command = [
        _claude_executable(), "--print",
        "--model", spec["model"],
        "--effort", spec["effort"],
        "--system-prompt", system,
        "--tools", "",
        "--strict-mcp-config",
        "--setting-sources", "",
        "--safe-mode",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--output-format", "json",
    ]
    # An empty key variable from .env must not override the signed-in account.
    environment = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY" or v}
    with tempfile.TemporaryDirectory() as empty:
        try:
            done = subprocess.run(
                command, input=user, cwd=empty, env=environment,
                capture_output=True, encoding="utf-8", timeout=240,
            )
        except subprocess.TimeoutExpired as error:
            raise JudgeError("the Claude CLI timed out") from error
    try:
        raw = json.loads(done.stdout)
    except json.JSONDecodeError as error:
        raise JudgeError(f"exit {done.returncode}: {(done.stderr or done.stdout)[:300]}") from error
    if raw.get("stop_reason") == "refusal":
        return _refused(), raw
    if raw.get("is_error"):
        raise JudgeError(str(raw.get("result"))[:300])
    if spec["model"] not in raw.get("modelUsage", {}):
        raise JudgeError(f"answered by another model: {list(raw.get('modelUsage', {}))}")
    kept = ("result", "stop_reason", "session_id", "usage", "modelUsage", "num_turns")
    return raw["result"], {k: raw.get(k) for k in kept}


_PROVIDERS = {"mimo": _call_mimo, "gemini": _call_gemini, "claude_cli": _call_claude_cli}


class Judge:
    def __init__(self, name: str, spec: dict, max_tokens: int, max_attempts: int) -> None:
        variable = spec.get("key_variable")
        key = os.environ.get(variable) if variable else ""
        if variable and not key:
            raise JudgeError(f"{variable} is not set (see .env.example)")
        self.name, self.spec = name, spec
        self._key, self._max_tokens, self._max_attempts = key, max_tokens, max_attempts
        self._interval = 60 / spec["requests_per_minute"]
        self._last_request = 0.0
        self._rate_lock = threading.Lock()

    def _wait_for_rate_limit(self) -> None:
        # The lock is held while sleeping so that parallel requests queue up.
        with self._rate_lock:
            delay = self._last_request + self._interval - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._last_request = time.monotonic()

    def ask(self, system: str, user: str, parse: Callable[[str], dict] = parse_verdict) -> tuple[dict, dict]:
        """Return the parsed answer and the raw API response."""
        call = _PROVIDERS[self.spec["provider"]]
        for attempt in range(1, self._max_attempts + 1):
            self._wait_for_rate_limit()
            try:
                text, raw = call(self.spec, self._key, system, user, self._max_tokens)
                return parse(text), raw
            except (JudgeError, requests.RequestException) as error:
                if attempt == self._max_attempts:
                    raise JudgeError(f"{self.name}: {error}") from error
                print(f"{self.name}: attempt {attempt} failed ({str(error)[:150]})", flush=True)
                time.sleep(min(2**attempt, 60))
        raise AssertionError("unreachable")
