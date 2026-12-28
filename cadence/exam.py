"""The exam: a fixed ruler, not a task driver.

Both arms play freely; this module only measures. Gates are checked continuously
against the observation and the first achievement of each is recorded. The coach
can read the results but cannot edit this file or its predicate vocabulary.

The same predicate evaluator also judges single menu options, so step-level
success and exam admission share one implementation -- but they read different
definitions, which is what keeps the coach from loosening its way to a promotion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ExamError(ValueError):
    """Raised when the exam file is malformed."""


@dataclass(frozen=True)
class Gate:
    """One tech-tree checkpoint.

    Attributes:
        id: Stable identifier used in results.
        label: Human-readable name.
        when: Predicate tree.
    """

    id: str
    label: str
    when: dict


@dataclass(frozen=True)
class Exam:
    """A loaded exam definition.

    Attributes:
        id: Exam identifier.
        label: Human-readable name.
        predicates: Allowed predicate vocabulary.
        gates: Checkpoints in reporting order.
        macro_steps: Step budget for one game.
        wall_seconds: Wall-clock budget for one game.
        play_seed: World seed used during Play.
        test_seeds: Held-out seeds used during Test.
        environment: Pinned world conditions shared by both arms.
        promote: Admission rules.
        control: Anti-luck control settings.
        knowledge: Recipe-channel settings.
        path: File it was loaded from.
    """

    id: str
    label: str
    predicates: frozenset[str]
    gates: tuple[Gate, ...]
    macro_steps: int
    wall_seconds: int
    stagnation_steps: int
    play_seed: str
    test_seeds: tuple[str, ...]
    environment: dict
    promote: dict
    control: dict
    knowledge: dict
    path: Path | None = None

    @classmethod
    def load(cls, path: Path) -> Exam:
        """Read and validate an exam file.

        Args:
            path: YAML file.

        Returns:
            The loaded exam.

        Raises:
            ExamError: If gates or budgets are missing.
        """
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        gates_raw = raw.get("gates") or []
        if not gates_raw:
            raise ExamError(f"{path}: no gates defined")
        gates = tuple(Gate(str(g["id"]), str(g.get("label") or g["id"]), g["when"]) for g in gates_raw)
        budget = raw.get("budget") or {}
        seeds = raw.get("seeds") or {}
        if not seeds.get("play") or not seeds.get("test"):
            raise ExamError(f"{path}: seeds.play and seeds.test are both required")
        return cls(
            id=str(raw.get("id") or path.stem),
            label=str(raw.get("label") or ""),
            predicates=frozenset(raw.get("predicates") or ()),
            gates=gates,
            macro_steps=int(budget.get("macro_steps") or 25),
            wall_seconds=int(budget.get("wall_seconds") or 3600),
            stagnation_steps=int(budget.get("stagnation_steps") or 0),
            play_seed=str(seeds["play"]),
            test_seeds=tuple(str(s) for s in seeds["test"]),
            environment=raw.get("environment") or {},
            promote=raw.get("promote") or {},
            control=raw.get("control") or {},
            knowledge=raw.get("knowledge") or {},
            path=path,
        )


@dataclass
class StepObservation:
    """What the predicates are allowed to look at.

    Attributes:
        inventory: Item name -> count after the step.
        blocks: Block names seen (voxels plus blockRecords).
        position: Position after the step.
        start_position: Position before the step, for the ``moved`` predicate.
        events: Raw ``[name, payload]`` pairs from the bridge.
    """

    inventory: dict[str, int] = field(default_factory=dict)
    blocks: set[str] = field(default_factory=set)
    position: dict | None = None
    start_position: dict | None = None
    events: list = field(default_factory=list)

    @classmethod
    def from_events(cls, events: list, start_position: dict | None = None) -> StepObservation:
        """Build an observation from a bridge event list.

        Args:
            events: Events returned by one ``env.step``.
            start_position: Position captured before the step ran.

        Returns:
            The observation the predicates read.
        """
        blocks: set[str] = set()
        inventory: dict[str, int] = {}
        position = None
        for name, payload in events:
            blocks.update(payload.get("blockRecords") or [])
            if name == "observe":
                blocks.update(payload.get("voxels") or [])
                inventory = dict(payload.get("inventory") or {})
                position = (payload.get("status") or {}).get("position")
        return cls(inventory, blocks, position, start_position, list(events))


def evaluate(node: Any, obs: StepObservation) -> bool:
    """Evaluate a predicate tree against an observation.

    Args:
        node: Predicate dict, or a list under ``all`` / ``any``.
        obs: The observation to judge.

    Returns:
        Whether the predicate holds. An empty or None node is False.

    Raises:
        ExamError: On an unknown predicate key.
    """
    if not node:
        return False
    if not isinstance(node, dict):
        raise ExamError(f"predicate node must be a mapping, got {type(node).__name__}")
    results = []
    for key, arg in node.items():
        if key == "all":
            results.append(all(evaluate(child, obs) for child in arg))
        elif key == "any":
            results.append(any(evaluate(child, obs) for child in arg))
        elif key == "item":
            results.append(obs.inventory.get(arg["name"], 0) >= int(arg.get("min", 1)))
        elif key == "item_any":
            total = sum(obs.inventory.get(n, 0) for n in arg["names"])
            results.append(total >= int(arg.get("min", 1)))
        elif key == "block_nearby":
            results.append(arg["name"] in obs.blocks)
        elif key == "moved":
            results.append(_distance(obs.start_position, obs.position) >= float(arg.get("min", 1)))
        elif key == "has_event":
            results.append(any(name == "onSave" and p.get("onSave") == arg["marker"] for name, p in obs.events))
        else:
            raise ExamError(f"unknown predicate {key!r}")
    return all(results)


def _distance(start: dict | None, end: dict | None) -> float:
    """Horizontal-plus-vertical distance between two positions; 0 if either is missing."""
    if not start or not end:
        return 0.0
    return math.dist([start.get(k, 0.0) for k in ("x", "y", "z")], [end.get(k, 0.0) for k in ("x", "y", "z")])


class GateTracker:
    """Records the first achievement of each gate during one game.

    Attributes:
        exam: The exam being measured.
        results: Gate id -> achievement record.
    """

    def __init__(self, exam: Exam) -> None:
        """Start with every gate unachieved.

        Args:
            exam: Loaded exam definition.
        """
        self.exam = exam
        self.results: dict[str, dict] = {
            gate.id: {"label": gate.label, "achieved": False, "macro_step": None, "wall_seconds": None}
            for gate in exam.gates
        }

    def update(self, obs: StepObservation, macro_step: int, wall_seconds: float) -> list[str]:
        """Check every unachieved gate and stamp the ones that just passed.

        Args:
            obs: Observation after the latest step.
            macro_step: Index of the macro step that just finished.
            wall_seconds: Elapsed wall time of the game.

        Returns:
            Ids of gates achieved by this call.
        """
        newly = []
        for gate in self.exam.gates:
            record = self.results[gate.id]
            if record["achieved"]:
                continue
            if evaluate(gate.when, obs):
                record.update(
                    achieved=True,
                    macro_step=macro_step,
                    wall_seconds=round(wall_seconds, 1),
                    inventory=dict(obs.inventory),
                )
                newly.append(gate.id)
        return newly

    def passed(self) -> int:
        """Number of gates achieved."""
        return sum(1 for r in self.results.values() if r["achieved"])

    def all_passed(self) -> bool:
        """Whether every gate was achieved."""
        return self.passed() == len(self.exam.gates)

    def score(self) -> tuple[int, float]:
        """Admission score: more gates first, then earlier completion.

        Returns:
            Tuple of (gates passed, negative time to the last gate achieved).
            Higher is better on both components.
        """
        times = [r["wall_seconds"] for r in self.results.values() if r["achieved"]]
        return self.passed(), -(max(times) if times else float("inf"))

    def summary(self) -> dict:
        """JSON-serializable result for ``runs/``."""
        return {
            "exam": self.exam.id,
            "gates_passed": self.passed(),
            "gates_total": len(self.exam.gates),
            "all_passed": self.all_passed(),
            "gates": self.results,
        }