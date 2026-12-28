"""Load, validate and version the playbook -- Cadence's main evolving object.

The book carries four evolvable parts: goal, notes, the decision menu, and the
Planner configuration. The coach rewrites it between games; a candidate only
becomes the incumbent after passing the exam. During a game it is frozen.

A menu option has three distinct fields: ``criteria`` (the description Jev sees,
which is the decision API's own field name), ``goal`` (what Action writes code
for) and ``done_when`` (what the scoring program checks). They are not the same
thing, and the exam's gates live elsewhere so the coach cannot loosen admission.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REQUIRED_PLACEHOLDERS = ("{goal}", "{notes}", "{observation}", "{menu_names}")
PREDICATE_PARAMS = {"name", "names", "min", "marker"}


class PlaybookError(ValueError):
    """Raised when a book is malformed or references predicates it may not use."""


@dataclass(frozen=True)
class MenuOption:
    """One selectable macro step.

    Attributes:
        name: Option key; what Jev returns.
        criteria: Description shown to Jev.
        goal: Natural-language target handed to Action.
        done_when: Predicate tree for the scoring program, or None if unscored.
    """

    name: str
    criteria: str
    goal: str
    done_when: dict | None


@dataclass(frozen=True)
class PlannerConfig:
    """In-game direction layer; every field here is evolvable by the coach.

    Attributes:
        model_role: Which configured chat model to use.
        every_k_steps: Refresh the plan every K macro steps.
        refresh_on: Extra triggers forcing a refresh.
        max_plan_chars: Soft cap on the plan text.
        prompt: Template with placeholders filled at call time.
        enabled: False disables the Planner entirely (no-planner ablation);
            Jev then selects from the menu without a plan.
    """

    model_role: str
    every_k_steps: int
    refresh_on: tuple[str, ...]
    max_plan_chars: int
    prompt: str
    enabled: bool = True


@dataclass(frozen=True)
class Playbook:
    """A versioned book.

    Attributes:
        version: Version id, e.g. ``p0`` or ``r2_c1``.
        parent: Version this one was rewritten from, or None for the seed book.
        goal: What the agent is trying to achieve in free play.
        notes: Game facts and strategy hints the coach maintains.
        planner: Direction-layer configuration.
        menu: Ordered option name -> option.
        reflex: Reserved for v2; unused in v1.
        selector_mode: "jev" (proprietary decision endpoint) or "chat" (the
            ordinary chat model picks from the same menu -- chatselect ablation).
        path: File it was loaded from, if any.
    """

    version: str
    parent: str | None
    goal: str
    notes: tuple[str, ...]
    planner: PlannerConfig
    menu: dict[str, MenuOption]
    reflex: dict
    selector_mode: str = "jev"
    path: Path | None = None

    @classmethod
    def load(cls, path: Path, predicates: set[str] | None = None) -> Playbook:
        """Read and validate a book.

        Args:
            path: YAML file.
            predicates: Allowed predicate vocabulary (from the exam). When given,
                every ``done_when`` is checked against it.

        Returns:
            The validated book.

        Raises:
            PlaybookError: On a missing field, an empty menu, or an unknown predicate.
        """
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for field in ("version", "goal", "menu", "planner"):
            if field not in raw:
                raise PlaybookError(f"{path}: missing '{field}'")
        menu_raw = raw["menu"] or {}
        if not menu_raw:
            raise PlaybookError(f"{path}: menu is empty")

        menu: dict[str, MenuOption] = {}
        for name, option in menu_raw.items():
            option = option or {}
            if not option.get("criteria") or not option.get("goal"):
                raise PlaybookError(f"{path}: menu.{name} needs both criteria and goal")
            done_when = option.get("done_when")
            if predicates is not None and done_when is not None:
                _check_predicates(done_when, predicates, f"{path.name}:menu.{name}")
            menu[name] = MenuOption(name, str(option["criteria"]), str(option["goal"]), done_when)

        planner_raw = raw["planner"] or {}
        prompt = str(planner_raw.get("prompt") or "")
        missing = [p for p in REQUIRED_PLACEHOLDERS if p not in prompt]
        if missing:
            raise PlaybookError(f"{path}: planner.prompt missing placeholders {missing}")
        planner = PlannerConfig(
            model_role=str(planner_raw.get("model_role") or "planner"),
            every_k_steps=int(planner_raw.get("every_k_steps") or 3),
            refresh_on=tuple(planner_raw.get("refresh_on") or ()),
            max_plan_chars=int(planner_raw.get("max_plan_chars") or 200),
            prompt=prompt,
            enabled=bool(planner_raw.get("enabled", True)),
        )
        selector_mode = str(raw.get("selector_mode") or "jev")
        if selector_mode not in ("jev", "chat"):
            raise PlaybookError(f"{path}: selector_mode must be 'jev' or 'chat'")
        return cls(
            version=str(raw["version"]),
            parent=raw.get("parent"),
            goal=str(raw["goal"]).strip(),
            notes=tuple(str(n) for n in (raw.get("notes") or ())),
            planner=planner,
            menu=menu,
            reflex=raw.get("reflex") or {},
            selector_mode=selector_mode,
            path=path,
        )

    def criteria_menu(self) -> dict[str, str]:
        """Option name -> description, in the shape the decision API expects."""
        return {name: option.criteria for name, option in self.menu.items()}

    def option(self, name: str) -> MenuOption:
        """Look up an option.

        Args:
            name: Option key returned by Jev.

        Returns:
            The option.

        Raises:
            PlaybookError: If the name is not in the menu.
        """
        if name not in self.menu:
            raise PlaybookError(f"option {name!r} is not in book {self.version}")
        return self.menu[name]

    def save(self, path: Path) -> None:
        """Write the book back out, preserving field order a human can read.

        Args:
            path: Destination YAML file.
        """
        data: dict[str, Any] = {
            "version": self.version,
            "parent": self.parent,
            "selector_mode": self.selector_mode,
            "goal": self.goal,
            "notes": list(self.notes),
            "planner": {
                "model_role": self.planner.model_role,
                "every_k_steps": self.planner.every_k_steps,
                "refresh_on": list(self.planner.refresh_on),
                "max_plan_chars": self.planner.max_plan_chars,
                "prompt": self.planner.prompt,
                "enabled": self.planner.enabled,
            },
            "menu": {
                name: {"criteria": o.criteria, "goal": o.goal, "done_when": o.done_when}
                for name, o in self.menu.items()
            },
            "reflex": self.reflex,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=100), encoding="utf-8")


def _check_predicates(node: Any, allowed: set[str], where: str) -> None:
    """Reject any predicate key outside the human-fixed vocabulary."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key not in allowed and key not in PREDICATE_PARAMS:
                raise PlaybookError(f"{where}: predicate {key!r} is not in the exam vocabulary")
            _check_predicates(value, allowed, where)
    elif isinstance(node, list):
        for item in node:
            _check_predicates(item, allowed, where)