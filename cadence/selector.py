"""Jev selector: the duck-typed stand-in for Voyager's CurriculumAgent.

Upstream ``learn()`` asks the curriculum for ``(task, context)``; this class
answers with a menu option chosen by the decision model instead of an
open-ended LLM curriculum. The menu always comes from the frozen playbook, the
state is rendered text (the preflight showed text beats raw JSON), and the
Planner's focus is advice, not a command -- Jev may deviate, and the deviation
is recorded as the plan-alignment signal.
"""

from __future__ import annotations

import time
from typing import Any

from cadence.jev import JevChoice, JevClient, JevError
from cadence.observation import inventory_of, render_text
from cadence.playbook import MenuOption, Playbook
from cadence.planner import PlannerResult
from cadence.recipes import RecipeKnowledge, book_targets, option_targets

INSTRUCTIONS = (
    "Select the single best next macro step for this bot, given its inventory, "
    "surroundings and current plan. Follow the plan's focus when it fits the "
    "situation; each option's description says when that option applies."
)


class JevSelector:
    """Curriculum-shaped wrapper around one Jev choice per macro step.

    Attributes:
        book: The frozen playbook.
        jev: Decision-model client.
        recipes: Recipe knowledge channel, or None to disable injection.
        completed_tasks: Tasks (option goals) that passed the program gate.
        failed_tasks: Tasks that exhausted their retries.
        current_option: The option selected for the macro step in flight.
        last_choice: Serialisable record of the latest selection, for the trace.
    """

    def __init__(
        self,
        book: Playbook,
        jev: JevClient,
        recipes: RecipeKnowledge | None = None,
        instructions: str = INSTRUCTIONS,
        chat_client: Any = None,
    ) -> None:
        """Bind the book, the decision client and the knowledge channel.

        Args:
            book: Loaded playbook.
            jev: Configured decision-model client.
            recipes: Precise recipe table; None disables the channel.
            instructions: Question wording shown to Jev.
            chat_client: Chat model with ``.invoke(messages)``; required when
                ``book.selector_mode == "chat"`` (chatselect ablation).

        Raises:
            ValueError: If chat mode is requested without a chat client.
        """
        if book.selector_mode == "chat" and chat_client is None:
            raise ValueError("selector_mode='chat' requires a chat_client")
        self.book = book
        self.jev = jev
        self.recipes = recipes
        self.instructions = instructions
        self.chat_client = chat_client
        self.completed_tasks: list[str] = []
        self.failed_tasks: list[str] = []
        self.current_option: MenuOption | None = None
        self.last_choice: dict[str, Any] | None = None
        self._targets = book_targets(book)

    @property
    def progress(self) -> int:
        """Number of completed macro steps (curriculum-compatible)."""
        return len(self.completed_tasks)

    def knowledge_text(self, events: list, focus_name: str | None = None) -> str:
        """Render the recipes relevant to this observation and focus.

        Args:
            events: Latest bridge events.
            focus_name: Menu option the Planner focused on, if any.

        Returns:
            Recipe text block, or ``""`` when the channel is off / nothing fits.
        """
        if self.recipes is None:
            return ""
        focus_targets: set[str] = set()
        if focus_name and focus_name in self.book.menu:
            focus_targets = option_targets(self.book.option(focus_name))
        return self.recipes.text_for(inventory_of(events), self._targets, focus_targets)

    def propose_next_task(
        self,
        *,
        events: list,
        chest_observation: str,
        max_retries: int = 5,
        plan: PlannerResult | None = None,
    ) -> tuple[str, str]:
        """Choose one menu option and return it as ``(task, context)``.

        Args:
            events: Latest bridge events (the observation to judge).
            chest_observation: Action agent's chest summary.
            max_retries: Attempts on a decision-endpoint failure.
            plan: Current Planner direction, if any.

        Returns:
            Tuple of (option goal for Action, context with criteria + recipes).

        Raises:
            JevError: If every attempt failed or the answer is out of menu.
        """
        focus = plan.focus if plan and plan.valid else None
        recipes = self.knowledge_text(events, focus)
        state = render_text(events, chest_observation)
        state += f"\n\nBook goal: {self.book.goal}"
        if plan and plan.valid:
            state += f"\nCurrent plan: {plan.plan}\nFocus: {plan.focus}"
        if recipes:
            state += "\n\n" + recipes

        if self.book.selector_mode == "chat":
            choice = self._choose_chat(state, max_retries)
        else:
            choice = None
            last_error: JevError | None = None
            for _ in range(max(1, max_retries)):
                try:
                    choice = self.jev.choose(
                        state=state,
                        menu=self.book.criteria_menu(),
                        instructions=self.instructions,
                    )
                    break
                except JevError as exc:
                    last_error = exc
            if choice is None:
                raise last_error or JevError("selection failed")

        option = self.book.option(choice.option)
        self.current_option = option
        self.last_choice = {
            "selector": self.book.selector_mode,
            "option": choice.option,
            "confidence": choice.confidence,
            "probabilities": choice.probabilities,
            "latency_ms": choice.latency_ms,
            "input_tokens": choice.input_tokens,
            "request_id": choice.request_id,
            "plan": plan.plan if plan and plan.valid else None,
            "plan_focus": focus,
            "plan_aligned": bool(focus and choice.option == focus),
            "state_chars": len(state),
        }
        context = option.criteria
        if recipes:
            context += "\n\n" + recipes
        return option.goal, context

    def _choose_chat(self, state: str, max_retries: int) -> JevChoice:
        """Chat-model selection: same menu, state and output schema as Jev.

        Replaces the proprietary decision endpoint with the ordinary chat model
        (chatselect ablation), so the mechanism is reproducible without that API.
        Probabilities are unavailable in this mode (empty dict); confidence is
        the model's self-report, recorded as such.

        Args:
            state: Rendered observation + plan + recipes (identical to Jev's).
            max_retries: Attempts on a model/parse failure.

        Returns:
            A JevChoice-shaped record for the trace.

        Raises:
            JevError: If every attempt failed or stayed out of menu.
        """
        from voyager.llm_compat import HumanMessage
        from voyager.utils.json_utils import fix_and_parse_json

        menu_text = "\n".join(f"- {name}: {opt.criteria}" for name, opt in self.book.menu.items())
        prompt = (
            f"{self.instructions}\n\n{state}\n\n"
            f"Menu (choose exactly one name):\n{menu_text}\n\n"
            'Output JSON only: {"choice": "<one menu name>", "confidence": <0.0-1.0>, "reason": "<short>"}'
        )
        last_error: Exception | None = None
        for _ in range(max(1, max_retries)):
            start = time.monotonic()
            try:
                reply = self.chat_client.invoke([HumanMessage(content=prompt)])
                content = str(reply.content).strip()
                if content.startswith("```"):  # strip markdown fences models sometimes add
                    content = content.split("\n", 1)[-1].rsplit("```", 1)[0]
                data = fix_and_parse_json(content)
                name = str(data.get("choice", ""))
                if name not in self.book.menu:
                    raise ValueError(f"choice {name!r} not in menu")
                confidence = min(1.0, max(0.0, float(data.get("confidence", 0.0))))
                return JevChoice(
                    option=name, confidence=confidence, probabilities={},
                    latency_ms=round((time.monotonic() - start) * 1000, 1),
                    input_tokens=0, request_id="chat", raw=data,
                )
            except Exception as exc:  # noqa: BLE001 - retry any model/parse failure
                last_error = exc
        raise JevError(f"chat selection failed: {last_error}")

    def update_exploration_progress(self, info: dict) -> None:
        """Record the macro-step outcome (curriculum-compatible).

        Args:
            info: The ``info`` dict returned by the final attempt.
        """
        task = info["task"]
        if info["success"]:
            self.completed_tasks.append(task)
        else:
            self.failed_tasks.append(task)
