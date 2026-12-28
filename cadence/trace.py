"""Per-attempt trace of a run, so reviewing it never needs the terminal.

Upstream keeps only what it needs to continue: ``info`` carries the task, the
verdict and the conversations, but drops the Critic's critique, the failed
JavaScript and the raw error events. The outer loop's Review step needs exactly
those, and the Critic short-circuits without any text when a step raised a JS
error (``agents/critic.py:38-41``), which is the most common failure class.

This module wraps the seams that still see that information and writes one
record per attempt. No vendored file is modified: wrappers are installed on the
instance, so the same tracer works for the Voyager-like baseline and for Cadence.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

_SLUG_RE = re.compile(r"[^0-9A-Za-z]+")


def _slug(text: str, limit: int = 48) -> str:
    """Filesystem-safe short name for a task."""
    return _SLUG_RE.sub("_", text).strip("_")[:limit] or "task"


def _inventory(events: list) -> dict[str, int]:
    """Item counts from the final observation of an event list."""
    for name, payload in reversed(events):
        if name == "observe":
            return dict(payload.get("inventory") or {})
    return {}


def _snapshot(events: list) -> dict[str, Any]:
    """The parts of the final observation worth comparing across attempts."""
    for name, payload in reversed(events):
        if name == "observe":
            status = payload.get("status") or {}
            return {
                "inventory": dict(payload.get("inventory") or {}),
                "position": status.get("position"),
                "biome": status.get("biome"),
                "health": status.get("health"),
                "food": status.get("food"),
                "elapsed_ticks": status.get("elapsedTime"),
                "voxels": payload.get("voxels"),
            }
    return {}


def _delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    """Signed item-count change; keys that did not move are omitted."""
    keys = set(before) | set(after)
    return {k: after.get(k, 0) - before.get(k, 0) for k in sorted(keys) if after.get(k, 0) != before.get(k, 0)}


class RunTrace:
    """Writes ``trace/attempts.jsonl`` plus the code and raw events of every attempt.

    Attributes:
        dir: Trace directory inside the run directory.
        attempts: Number of attempt records written so far.
    """

    def __init__(self, run_dir: Path, meta: dict[str, Any]) -> None:
        """Create the trace directory and record what produced this run.

        Args:
            run_dir: Run directory (the same one holding ``ckpt/`` and ``summary.json``).
            meta: Secret-free provenance: models, ports, budgets, label.
        """
        self.dir = run_dir / "trace"
        (self.dir / "code").mkdir(parents=True, exist_ok=True)
        (self.dir / "events").mkdir(parents=True, exist_ok=True)
        self.attempts = 0
        self._meta = {**meta, "started_at": datetime.now().isoformat(timespec="seconds")}
        (self.dir / "meta.json").write_text(json.dumps(self._meta, indent=2, ensure_ascii=False), encoding="utf-8")
        self._jsonl = (self.dir / "attempts.jsonl").open("a", encoding="utf-8")
        self._pending: dict[str, Any] = {}
        self._last_inventory: dict[str, int] = {}
        self._selector: dict[str, Any] | None = None
        self._rollout = -1

    def set_selector(self, choice: dict[str, Any]) -> None:
        """Attach the selector decision that led to the next task.

        Args:
            choice: Jev option, confidence, probabilities and cost; stored on the
                first attempt of the task it selected.
        """
        self._selector = choice

    def record_scoring(self, scoring: dict[str, Any]) -> None:
        """Attach the programmatic verdict to the attempt being recorded.

        Called from inside the scoring wrapper, i.e. while ``_pending`` holds the
        current attempt. Keeps the Critic's self-report and the program gate side
        by side, which is what the false-report rate is computed from.

        Args:
            scoring: Option name, program verdict, Critic self-report, critique.
        """
        self._pending["scoring"] = scoring

    def record_plan(self, entry: dict[str, Any]) -> None:
        """Append one Planner refresh to ``trace/plans.jsonl``.

        Args:
            entry: Plan, focus, reason, trigger and validity.
        """
        with (self.dir / "plans.jsonl").open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def attach(self, voyager: Any) -> None:
        """Install recording wrappers on a Voyager instance.

        Args:
            voyager: A constructed ``Voyager`` (or subclass) instance.
        """
        self._wrap_action(voyager.action_agent)
        self._wrap_critic(voyager.critic_agent)
        self._wrap_env(voyager.env)
        self._wrap_step(voyager)

    def close(self) -> None:
        """Flush the record stream and stamp the end time."""
        self._jsonl.close()
        self._meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
        self._meta["attempts"] = self.attempts
        (self.dir / "meta.json").write_text(json.dumps(self._meta, indent=2, ensure_ascii=False), encoding="utf-8")

    def _wrap_action(self, agent: Any) -> None:
        """Capture the generated JavaScript, including drafts that failed to parse."""
        original = agent.process_ai_message

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            if isinstance(result, dict):
                self._pending["program_name"] = result.get("program_name")
                self._pending["code"] = result.get("program_code")
            else:
                # A parse failure never reaches the game; upstream only prints it.
                self._pending["parse_error"] = result
            return result

        agent.process_ai_message = wrapped

    def _wrap_critic(self, agent: Any) -> None:
        """Capture the verdict, the critique text and the raw reply behind it."""
        original_check = agent.check_task_success
        original_llm = agent.llm
        replies: list[str] = []

        def llm(messages: Any) -> Any:
            reply = original_llm(messages)
            replies.append(reply.content)
            return reply

        def wrapped(**kwargs: Any) -> tuple[bool, str]:
            replies.clear()
            events = kwargs.get("events") or []
            errors = [payload.get("onError") for name, payload in events if name == "onError"]
            success, critique = original_check(**kwargs)
            self._pending["critic"] = {
                "success": success,
                "critique": critique,
                # With any onError the Critic returns (False, "") without calling the model.
                "short_circuited": bool(errors),
                "on_error": errors,
                "raw_replies": list(replies),
            }
            return success, critique

        agent.llm = llm
        agent.check_task_success = wrapped

    def _wrap_env(self, env: Any) -> None:
        """Snapshot the observation after every bridge call and keep the raw events."""
        original = env.step

        def wrapped(code: str, *args: Any, **kwargs: Any) -> list:
            events = original(code, *args, **kwargs)
            snapshot = _snapshot(events)
            self._pending.setdefault("observations", []).append(snapshot)
            self._pending["inventory_delta"] = _delta(self._last_inventory, _inventory(events))
            self._last_inventory = _inventory(events)
            self._pending.setdefault("raw_events", []).append(events)
            return events

        env.step = wrapped

    def _wrap_step(self, voyager: Any) -> None:
        """Emit one record per attempt, combining everything the wrappers saw."""
        original = voyager.step

        def wrapped() -> tuple:
            attempt = voyager.action_agent_rollout_num_iter
            if attempt == 0:
                self._rollout += 1
            self._pending = {
                "seq": self.attempts,
                "rollout": self._rollout,
                "task": voyager.task,
                "attempt": attempt,
                "ts": datetime.now().isoformat(timespec="seconds"),
            }
            if self._selector is not None:
                self._pending["selector"] = self._selector
                self._selector = None
            start = time.monotonic()
            messages, reward, done, info = original()
            record = {
                **self._pending,
                "success": info["success"],
                "done": done,
                "wall_seconds": round(time.monotonic() - start, 2),
            }
            conversations = info.get("conversations") or []
            if conversations:
                system, human, ai = conversations[-1]
                # The system message is the skill/primitive boilerplate; keep its size, not its text.
                record["prompt"] = {"human": human, "ai": ai, "system_chars": len(system)}
            record["code_file"] = self._write_code(record)
            record["events_file"] = self._write_events(record)
            record.pop("raw_events", None)
            record.pop("code", None)
            self._jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._jsonl.flush()
            self.attempts += 1
            return messages, reward, done, info

        voyager.step = wrapped

    def _write_code(self, record: dict[str, Any]) -> str | None:
        """Save this attempt's JavaScript, successful or not."""
        code = record.get("code")
        if not code:
            return None
        # The curriculum can propose the same task twice; seq keeps those drafts apart.
        name = f"{record['seq']:02d}_{_slug(record['task'])}_a{record['attempt']}.js"
        (self.dir / "code" / name).write_text(code, encoding="utf-8")
        return f"code/{name}"

    def _write_events(self, record: dict[str, Any]) -> str | None:
        """Save the raw bridge events so a failure can be replayed offline."""
        events = record.get("raw_events")
        if not events:
            return None
        name = f"{record['seq']:02d}_{_slug(record['task'])}_a{record['attempt']}.json"
        (self.dir / "events" / name).write_text(json.dumps(events, ensure_ascii=False), encoding="utf-8")
        return f"events/{name}"