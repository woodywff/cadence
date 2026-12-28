"""The coach: reads a game's trace between games and rewrites the playbook.

Review turns ``runs/<run>/trace/`` into a compact sheet (gates, per-step verdicts,
failed code diagnostics, Critic false reports, plan alignment). Rewrite asks a
chat model for N candidate books; every candidate is validated against the exam
predicate vocabulary before it may exist on disk. The coach can change goal /
notes / menu / planner -- never the exam, its gates, budgets or seeds.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from voyager.llm_compat import ChatOpenAI, HumanMessage, SystemMessage
from voyager.utils.json_utils import fix_and_parse_json

from cadence.playbook import Playbook, PlaybookError

SYSTEM = """You are the coach of a Minecraft-playing agent. Between games you rewrite its
playbook (the "book"). The book has four evolvable parts: goal, notes, the decision
menu, and the Planner configuration.

Hard rules:
- You may NOT change the exam: its gates, predicate vocabulary, budgets and seeds
  are fixed elsewhere and out of your reach. Do not invent predicates.
- done_when may only use: item {name,min}, item_any {names,min},
  block_nearby {name}, moved {min}, has_event {marker}, and all/any lists.
  has_event markers only exist as <block>_mined, <item>_placed, <mob>_killed.
- Menu option names are snake_case keys. Each option needs criteria (the description
  the decision model reads), goal (what the code-writing agent attempts) and
  done_when (the program gate for that option, or null for an unscored fallback).
- criteria should state sharp preconditions on inventory counts and visible blocks,
  so the decision model does not pick options whose work is already done.
- The Planner prompt must keep the placeholders {goal} {notes} {observation}
  {menu_names} and ask for JSON {"plan","focus","reason"}; focus must be a menu name.
- Diagnose before rewriting: use the failure diagnostics, false reports (Critic said
  success but the program gate failed), plan deviations and wasted steps as evidence.

Respond with JSON only:
{"diagnosis": "what went wrong and what to change",
 "candidates": [{"goal": str, "notes": [str], "planner": {...}, "menu": {...}}, ...]}
Produce exactly the requested number of candidates, each a complete book."""


def review_sheet(run_dir: Path) -> str:
    """Render one game's trace as the coach's review sheet.

    Args:
        run_dir: Run directory containing ``trace/`` and ``summary.json``.

    Returns:
        Compact text: gates, metrics, per-step outcomes with diagnostics, plans.
    """
    trace = run_dir / "trace"
    meta = json.loads((trace / "meta.json").read_text(encoding="utf-8"))
    attempts = [
        json.loads(line)
        for line in (trace / "attempts.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    gates = summary["gates"]["gates"]
    gate_text = " | ".join(
        f"{gid}: step {r['macro_step']} t={r['wall_seconds']}" if r["achieved"] else f"{gid}: NOT"
        for gid, r in gates.items()
    )
    false_reports = sum(
        1 for r in attempts if (r.get("scoring") or {}).get("critic_self_success") and not r["success"]
    )
    choices = [r["selector"] for r in attempts if r.get("selector")]
    aligned = sum(1 for c in choices if c.get("plan_aligned"))
    stuck = sum(1 for r in attempts if (r.get("scoring") or {}).get("stuck"))
    lines = [
        f"GAME {meta.get('label')} book={meta.get('book_version')} phase={meta.get('phase')} "
        f"seed={meta.get('seed')} steps={summary['macro_steps_run']}/{summary['macro_steps_budget']} "
        f"stop={summary['stop_reason']} wall={summary['wall_seconds']}s",
        f"GATES: {gate_text}",
        f"METRICS: attempts={len(attempts)} false_reports={false_reports} "
        f"plan_aligned={aligned}/{len(choices)} stuck={stuck} "
        f"skills={summary['skill_vectordb_count']}",
        "STEPS:",
    ]
    rollouts: dict[int, list[dict]] = {}
    for record in attempts:
        rollouts.setdefault(record.get("rollout", 0), []).append(record)
    for records in rollouts.values():
        first = records[0]
        selector = first.get("selector") or {}
        verdict = "PASS" if records[-1]["success"] else "FAIL"
        lines.append(
            f" {first.get('rollout')} {selector.get('option')} focus={selector.get('plan_focus')} "
            f"aligned={selector.get('plan_aligned')} conf={selector.get('confidence')} "
            f"-> {verdict} ({len(records)} attempts)"
        )
        for record in records:
            if record["success"]:
                continue
            scoring = record.get("scoring") or {}
            critic = record.get("critic") or {}
            delta = record.get("inventory_delta") or {}
            delta_text = ", ".join(f"{v:+d} {k}" for k, v in delta.items()) or "no item change"
            lines.append(f"   a{record['attempt']} {delta_text}")
            for error in critic.get("on_error") or []:
                lines.append(f"     error: {str(error).splitlines()[0][:140]}")
            critique = critic.get("critique") or scoring.get("critique")
            if critique:
                lines.append(f"     critique: {critique[:180]}")
    plans_file = trace / "plans.jsonl"
    if plans_file.is_file():
        lines.append("PLANS:")
        for line in plans_file.read_text(encoding="utf-8").splitlines():
            if line:
                plan = json.loads(line)
                lines.append(
                    f" step {plan.get('macro_step')} ({plan.get('trigger')}): "
                    f"focus={plan.get('focus')} {str(plan.get('plan'))[:140]}"
                )
    return "\n".join(lines)


class Coach:
    """Chat-model coach producing validated candidate books.

    Attributes:
        llm: The chat model used for Review/Rewrite.
        playbook_dir: Where candidate books are written.
    """

    def __init__(self, model_name: str, playbook_dir: Path, request_timeout: float = 300) -> None:
        """Bind the model and the book directory.

        Args:
            model_name: Chat model id for the coach role.
            playbook_dir: Directory for versioned books.
            request_timeout: Per-call timeout in seconds.
        """
        self.llm = ChatOpenAI(model_name=model_name, temperature=0.3, request_timeout=request_timeout)
        self.playbook_dir = playbook_dir

    def rewrite(
        self,
        *,
        incumbent: Playbook,
        sheet: str,
        gates: dict,
        memory: list[str],
        n: int,
        round_idx: int,
        predicates: set[str],
    ) -> list[Playbook]:
        """Produce up to N validated candidate books for one outer round.

        Args:
            incumbent: The current book (parent of every candidate).
            sheet: Review sheet of the incumbent's Play game.
            gates: Gate results of that Play game.
            memory: Failure memory from earlier rounds.
            n: Requested number of candidates.
            round_idx: Round number, used in candidate version ids.
            predicates: Exam predicate vocabulary for validation.

        Returns:
            Validated candidates saved under ``playbook_dir``; possibly empty.
        """
        self.playbook_dir.mkdir(parents=True, exist_ok=True)
        book_yaml = incumbent.path.read_text(encoding="utf-8") if incumbent.path else ""
        prompt = (
            f"Review sheet of the incumbent's last game:\n{sheet}\n\n"
            f"Gate results:\n{json.dumps(gates, ensure_ascii=False)}\n\n"
            f"Failure memory from earlier rounds:\n" + ("\n".join(memory) or "(none)") + "\n\n"
            f"Current book (version {incumbent.version}):\n{book_yaml}\n\n"
            f"Write {n} candidate books for round {round_idx}. Each must differ meaningfully "
            f"from the incumbent and from each other (menu wording, notes, goal or Planner "
            f"cadence). Keep what worked; fix what the diagnostics show."
        )
        feedback = ""
        for _ in range(2):
            reply = self.llm(
                [SystemMessage(content=SYSTEM), HumanMessage(content=prompt + feedback)]
            ).content
            parsed = self._parse(reply)
            candidates_raw = (parsed or {}).get("candidates") or []
            books: list[Playbook] = []
            errors: list[str] = []
            for i, raw in enumerate(candidates_raw[:n]):
                version = f"r{round_idx}_c{i}"
                path = self.playbook_dir / f"{version}.yaml"
                # Overlay the coach's planner edits on the incumbent's config so a
                # partial planner dict keeps a valid prompt template.
                planner = {
                    "model_role": incumbent.planner.model_role,
                    "every_k_steps": incumbent.planner.every_k_steps,
                    "refresh_on": list(incumbent.planner.refresh_on),
                    "max_plan_chars": incumbent.planner.max_plan_chars,
                    "prompt": incumbent.planner.prompt,
                }
                planner.update(raw.get("planner") or {})
                data = {
                    "version": version,
                    "parent": incumbent.version,
                    "goal": raw.get("goal") or incumbent.goal,
                    "notes": raw.get("notes") or list(incumbent.notes),
                    "planner": planner,
                    "menu": raw.get("menu") or {},
                    "reflex": incumbent.reflex,
                }
                path.write_text(
                    yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=100),
                    encoding="utf-8",
                )
                try:
                    books.append(Playbook.load(path, predicates=predicates))
                except (PlaybookError, KeyError, TypeError, ValueError) as exc:
                    path.unlink(missing_ok=True)
                    errors.append(f"candidate {i}: {exc}")
            if books:
                return books
            feedback = (
                "\n\nYour previous reply produced no valid book. Errors:\n"
                + "\n".join(errors or ["missing candidates"])
                + "\nReply again with JSON only."
            )
        return []

    @staticmethod
    def _parse(reply: str) -> dict | None:
        """Parse the coach reply; None when unusable."""
        try:
            parsed = fix_and_parse_json(reply, try_to_fix_with_gpt=False)
        except Exception:  # noqa: BLE001 - any parse failure means retry
            return None
        return parsed if isinstance(parsed, dict) else None
