"""Client for Aliyun's decision model (Jev), the Cadence in-loop selector.

One forward pass over ``state`` + ``questions`` returns a chosen option name with
probabilities. The API generates no text, so Jev structurally cannot write action
code. The option menu (the API's own ``criteria`` field) always comes from the
versioned playbook; the caller supplies the observation as ``state``.

API reference: https://help.aliyun.com/zh/model-studio/decision-model-api
"""

from __future__ import annotations

from dataclasses import dataclass, field

import requests

MAX_OPTIONS = 255  # provider limit for a single `choice` question


class JevError(RuntimeError):
    """Raised when the decision endpoint fails or returns an unusable answer."""


@dataclass(frozen=True)
class JevChoice:
    """One selection, carrying everything needed to replay it from ``runs/``.

    Attributes:
        option: Chosen option name (a key of the menu).
        confidence: Model-reported confidence.
        probabilities: Per-option probabilities, summing to 1.
        latency_ms: Server-side latency.
        input_tokens: Billed input tokens (the API reports no output tokens).
        request_id: Provider request id, for troubleshooting.
        raw: Full response body.
    """

    option: str
    confidence: float
    probabilities: dict[str, float]
    latency_ms: float
    input_tokens: int
    request_id: str
    raw: dict = field(repr=False)


class JevClient:
    """Thin HTTP wrapper around ``<base_url>/systemone``.

    Attributes:
        url: Full decision endpoint.
        model: Decision-model id.
        timeout: Per-request timeout in seconds.
    """

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60.0) -> None:
        """Store the endpoint and credentials.

        Args:
            base_url: OpenAI-compatible base ending in ``/compatible-mode/v1``.
            api_key: Bearer token; never logged.
            model: Decision-model id, e.g. ``decision-model``.
            timeout: Per-request timeout in seconds.
        """
        self.url = f"{base_url.rstrip('/')}/systemone"
        self.model = model
        self.timeout = timeout
        self._headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        # Per-client usage counters; one client per game, so these are per-game.
        self.stats: dict[str, float] = {
            "calls": 0,
            "input_tokens": 0,
            "latency_ms": 0.0,
            "failures": 0,
        }

    def choose(
        self,
        state: str,
        menu: dict[str, str],
        instructions: str = "",
        question_id: str = "next",
    ) -> JevChoice:
        """Pick one option from ``menu`` given the observation text ``state``.

        Args:
            state: Observation the selector judges (rendered text or a JSON-able object).
            menu: Option name -> option description; 1-255 entries.
            instructions: Question wording / rubric shown to the model.
            question_id: Caller-chosen question key, echoed in the response.

        Returns:
            The selection with probabilities and billing/latency metadata.

        Raises:
            JevError: On transport failure, non-200 response, or an answer that
                does not name one of the offered options.
        """
        if not menu:
            raise JevError("menu is empty; Jev needs at least one option")
        if len(menu) > MAX_OPTIONS:
            raise JevError(f"menu has {len(menu)} options; the API allows {MAX_OPTIONS}")
        question: dict = {"type": "choice", "criteria": dict(menu)}
        if instructions:
            question["instructions"] = instructions
        payload = {"model": self.model, "state": state, "questions": {question_id: question}}
        self.stats["calls"] += 1

        try:
            resp = requests.post(self.url, json=payload, headers=self._headers, timeout=self.timeout)
        except requests.RequestException as exc:
            self.stats["failures"] += 1
            raise JevError(f"{type(exc).__name__}: {exc}") from exc
        if resp.status_code != 200:
            self.stats["failures"] += 1
            raise JevError(f"HTTP {resp.status_code}: {resp.text[:400]}")
        try:
            body = resp.json()
        except ValueError as exc:
            self.stats["failures"] += 1
            raise JevError(f"non-JSON response: {resp.text[:400]}") from exc

        answer = (body.get("answers") or {}).get(question_id) or {}
        option = answer.get("choice")
        if option not in menu:
            # An out-of-menu answer means the playbook and the caller disagree; never guess.
            self.stats["failures"] += 1
            raise JevError(f"answer {option!r} is not in the menu; body={str(body)[:400]}")
        usage = body.get("usage") or {}
        self.stats["input_tokens"] += int(usage.get("input_tokens") or 0)
        self.stats["latency_ms"] += float(body.get("latency_ms") or 0.0)
        return JevChoice(
            option=option,
            confidence=float(answer.get("confidence") or 0.0),
            probabilities=answer.get("probabilities") or {},
            latency_ms=float(body.get("latency_ms") or 0.0),
            input_tokens=int(usage.get("input_tokens") or 0),
            request_id=str(body.get("request_id") or ""),
            raw=body,
        )