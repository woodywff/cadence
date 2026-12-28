"""The in-game direction layer: a chat model that reads the book and the world.

Agnes runs a Planner (~every 30 game seconds) above a fast decision model; v1
keeps the same two-layer split but counts macro steps instead of game seconds,
because the paused turn-based harness has no real-time clock. The prompt
template, refresh cadence and triggers all live in the playbook, so the coach
can evolve them. The Planner never writes code and never picks the action --
it only produces ``{plan, focus, reason}``, and Jev decides whether to follow.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from voyager.llm_compat import ChatOpenAI, HumanMessage
from voyager.utils.json_utils import fix_and_parse_json

from cadence.playbook import Playbook


class _SafeDict(dict):
    """format_map helper: unknown placeholders stay literal instead of raising."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


@dataclass(frozen=True)
class PlannerResult:
    """One direction refresh, carrying everything needed to replay it.

    Attributes:
        plan: One-sentence intent.
        focus: Menu option name the plan points at, or None when invalid.
        reason: Why this direction now.
        valid: Whether focus names a real menu option.
        refresh_reason: What triggered this refresh (cadence / death / ...).
        raw: Full model reply.
        wall_seconds: Call duration.
    """

    plan: str
    focus: str | None
    reason: str
    valid: bool
    refresh_reason: str
    raw: str
    wall_seconds: float


class Planner:
    """Renders the book's prompt template and parses the direction reply.

    Attributes:
        book: The frozen playbook supplying goal / notes / menu / template.
        llm: Chat model (not the decision model).
    """

    def __init__(
        self,
        book: Playbook,
        model_name: str,
        temperature: float = 0,
        request_timeout: float = 480,
    ) -> None:
        """Bind the book and the chat model.

        Args:
            book: Loaded playbook.
            model_name: Chat model id for the planner role.
            temperature: Sampling temperature.
            request_timeout: Per-call timeout in seconds.
        """
        self.book = book
        self.llm = ChatOpenAI(
            model_name=model_name,
            temperature=temperature,
            request_timeout=request_timeout,
        )

    def refresh(
        self,
        *,
        observation: str,
        last_plan: str = "",
        recent_failures: str = "",
        recipes: str = "",
        refresh_reason: str = "",
    ) -> PlannerResult:
        """Produce a new direction from the rendered world state.

        Args:
            observation: Rendered observation text (may include recipes).
            last_plan: Previous plan text, or empty on the first refresh.
            recent_failures: Short summary of the latest failed macro steps.
            recipes: Relevant recipe text, offered to templates that use it.
            refresh_reason: Trigger name, recorded for review.

        Returns:
            The parsed direction. On an invalid focus the model is corrected
            once; if it still fails, ``valid`` is False and the caller keeps
            the previous plan.
        """
        cfg = self.book.planner
        prompt = cfg.prompt.format_map(
            _SafeDict(
                goal=self.book.goal,
                notes="\n".join(f"- {n}" for n in self.book.notes) or "(none)",
                observation=observation,
                menu_names=", ".join(self.book.menu),
                last_plan=last_plan or "(none)",
                recent_failures=recent_failures or "(none)",
                recipes=recipes or "(none)",
            )
        )
        start = time.monotonic()
        reply = ""
        for attempt in range(2):
            reply = self.llm([HumanMessage(content=prompt)]).content
            parsed = self._parse(reply)
            focus = parsed.get("focus") if parsed else None
            if focus in self.book.menu:
                return PlannerResult(
                    plan=str(parsed.get("plan", ""))[: cfg.max_plan_chars],
                    focus=focus,
                    reason=str(parsed.get("reason", "")),
                    valid=True,
                    refresh_reason=refresh_reason,
                    raw=reply,
                    wall_seconds=round(time.monotonic() - start, 2),
                )
            prompt += (
                f"\n\nYour previous reply was invalid: focus={focus!r} is not in the menu. "
                f"Reply again with JSON only; focus must be one of: {', '.join(self.book.menu)}."
            )
        return PlannerResult(
            plan=last_plan,
            focus=None,
            reason="planner reply invalid after retry",
            valid=False,
            refresh_reason=refresh_reason,
            raw=reply,
            wall_seconds=round(time.monotonic() - start, 2),
        )

    @staticmethod
    def _parse(reply: str) -> dict | None:
        """Parse the JSON direction reply; None when unusable."""
        try:
            parsed = fix_and_parse_json(reply, try_to_fix_with_gpt=False)
        except Exception:  # noqa: BLE001 - any parse failure means retry
            return None
        return parsed if isinstance(parsed, dict) else None
