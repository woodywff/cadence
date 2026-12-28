"""The outer loop: Play -> Review -> Rewrite -> Test -> Promote, round by round.

The incumbent book is frozen during every game; only Promote swaps it. Play uses
seed A; Test uses the held-out seed, and an identical copy of the incumbent runs
on that same held-out seed as the anti-luck control. A candidate must finish
without error to be eligible. When the exam sets ``require_all_gates``, it must
also pass every gate. The best eligible candidate is promoted only if it scores
strictly better than the control on the same seed. Zero promotion is a legal
outcome; the round then keeps the incumbent and records failure memory.

``run_game`` is injected (scripts/cadence_run.run_game) so this module stays free
of server / process management and can be tested with a stub driver.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from voyager.llm_compat import usage_delta, usage_snapshot

from cadence.coach import Coach, review_sheet
from cadence.exam import Exam
from cadence.playbook import Playbook

GameFn = Callable[..., tuple[Path, dict]]


def sum_jev(summaries: list[dict]) -> dict:
    """Add per-game Jev counters into one scope total.

    Args:
        summaries: Game summaries carrying ``jev_usage``.

    Returns:
        Summed calls / input_tokens / latency_ms / failures.
    """
    total: dict = {}
    for summary in summaries:
        for key, value in (summary.get("jev_usage") or {}).items():
            total[key] = total.get(key, 0) + value
    return total


def score_of(summary: dict) -> tuple[int, float]:
    """Admission score: gates passed first, then earlier last-gate time.

    Args:
        summary: A game's summary dict.

    Returns:
        Tuple of (gates passed, negative time to last gate); higher is better.
    """
    gates = summary["gates"]
    times = [
        r["wall_seconds"]
        for r in gates["gates"].values()
        if r["achieved"] and r["wall_seconds"] is not None
    ]
    return gates["gates_passed"], -(max(times) if times else float("inf"))


def decide(tests: list[tuple[Playbook, dict]], control: dict, require_all_gates: bool = True) -> dict:
    """Apply the admission rule to one round's Test games.

    Args:
        tests: (candidate book, Test summary) pairs.
        control: Test summary of the identical-copy incumbent on the same seed.
        require_all_gates: True = candidate must pass every gate to be eligible
            (strict admission); False = any cleanly-finished candidate is eligible
            and promotion is decided purely by beating the control's score
            (relative admission, protocol v2). The anti-luck identical-copy control
            is preserved in both modes.

    Returns:
        Decision dict: promoted version/path or None, per-candidate scores,
        control score and a human-readable reason.
    """
    control_score = score_of(control)
    eligible = [
        (book, summary)
        for book, summary in tests
        if summary["error"] is None
        and (not require_all_gates or summary["gates"]["all_passed"])
    ]
    best = max(eligible, key=lambda pair: score_of(pair[1])) if eligible else None
    promoted = best[0] if best and score_of(best[1]) > control_score else None
    if promoted is not None:
        gate_clause = "passed all gates and " if require_all_gates else ""
        reason = (
            f"{promoted.version} {gate_clause}beat the identical-copy control "
            f"{score_of(best[1])} > {control_score} on the held-out seed"
        )
    elif not eligible:
        reason = (
            "no candidate passed all gates; incumbent kept with failure memory"
            if require_all_gates
            else "no candidate finished cleanly; incumbent kept with failure memory"
        )
    else:
        reason = (
            f"best eligible {best[0].version} scored {score_of(best[1])}, not better than "
            f"control {control_score}; incumbent kept"
        )
    return {
        "promoted": promoted.version if promoted else None,
        "promoted_path": str(promoted.path) if promoted else None,
        "require_all_gates": require_all_gates,
        "control_score": list(control_score),
        "control_gates": control["gates"]["gates_passed"],
        "candidates": [
            {
                "version": book.version,
                "gates_passed": summary["gates"]["gates_passed"],
                "all_passed": summary["gates"]["all_passed"],
                "score": list(score_of(summary)),
                "error": summary["error"],
            }
            for book, summary in tests
        ],
        "reason": reason,
    }


def find_completed(label: str, phase: str, root: Path) -> tuple[Path, dict] | None:
    """Find a finished game by label so an interrupted round can resume.

    Test games recorded before per-game usage deltas existed ran under the
    Windows file-name / encoding bugs, so their verdicts are not trustworthy;
    only ``usage_scope == "game"`` summaries are reusable for Test. Play games
    are reusable whenever they finished without error.

    Args:
        label: The game's provenance label.
        phase: ``play`` or ``test``.
        root: Repository root holding ``runs/``.

    Returns:
        (run_dir, summary) of the newest matching finished game, or None.
    """
    candidates = []
    for path in sorted((root / "runs" / f"cadence_{phase}").glob("*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("label") != label or summary.get("error") is not None:
            continue
        if phase == "test" and summary.get("usage_scope") != "game":
            continue
        candidates.append((path.parent, summary))
    return candidates[-1] if candidates else None


def run_round(
    *,
    round_idx: int,
    incumbent_path: Path,
    exam_path: Path,
    run_game: GameFn,
    coach: Coach,
    n_candidates: int,
    outer_dir: Path,
    memory: list[str],
    root: Path,
    resume: bool = False,
    macro_steps: int | None = None,
    config_path: Path | None = None,
) -> dict:
    """Run one outer round: Play, Review, Rewrite, Test (+control), Promote.

    Args:
        round_idx: 1-based round number.
        incumbent_path: Book the round starts from.
        exam_path: Exam YAML.
        run_game: Game driver returning (run_dir, summary).
        coach: Review/Rewrite model wrapper.
        n_candidates: Candidate books to request.
        outer_dir: Directory for review sheets and decisions.
        memory: Failure memory from earlier rounds.
        root: Repository root (for resume lookups under ``runs/``).
        resume: Reuse finished games and existing candidate books of this
            round instead of replaying them (functional-development policy:
            model switches and process kills do not invalidate finished games).
        macro_steps: Override the exam step budget (functional-development
            runs use a small budget; the performance phase uses the exam's).
        config_path: Model/settings YAML forwarded to every game; None uses
            the shared local config.

    Returns:
        The round's decision dict (also written to ``outer_dir``).
    """
    outer_dir.mkdir(parents=True, exist_ok=True)
    round_before = usage_snapshot()
    exam = Exam.load(exam_path)
    predicates = set(exam.predicates)
    play_label = f"r{round_idx}_play"
    found = find_completed(play_label, "play", root) if resume else None
    if found:
        play_dir, play_sum = found
        print(f"Round {round_idx}: reuse finished Play {play_dir.name}")
    else:
        play_dir, play_sum = run_game(
            book_path=incumbent_path, exam_path=exam_path, phase="play", label=play_label,
            macro_steps=macro_steps, config_path=config_path,
        )
    sheet = review_sheet(play_dir)
    (outer_dir / f"r{round_idx}_review.txt").write_text(sheet, encoding="utf-8")
    incumbent = Playbook.load(incumbent_path, predicates=predicates)
    existing = sorted((root / "playbooks").glob(f"r{round_idx}_c*.yaml")) if resume else []
    if existing:
        candidates = [Playbook.load(path, predicates=predicates) for path in existing]
        print(f"Round {round_idx}: reuse candidate books {[b.version for b in candidates]}")
    else:
        candidates = coach.rewrite(
            incumbent=incumbent,
            sheet=sheet,
            gates=play_sum["gates"],
            memory=memory,
            n=n_candidates,
            round_idx=round_idx,
            predicates=predicates,
        )
    tests: list[tuple[Playbook, dict]] = []
    for book in candidates:
        label = f"r{round_idx}_test_{book.version}"
        found = find_completed(label, "test", root) if resume else None
        if found:
            _, summary = found
            print(f"Round {round_idx}: reuse finished Test {label}")
        else:
            _, summary = run_game(
                book_path=book.path, exam_path=exam_path, phase="test", label=label,
                macro_steps=macro_steps, config_path=config_path,
            )
        tests.append((book, summary))
    control_label = f"r{round_idx}_control"
    found = find_completed(control_label, "test", root) if resume else None
    if found:
        _, control = found
        print(f"Round {round_idx}: reuse finished control")
    else:
        _, control = run_game(
            book_path=incumbent_path, exam_path=exam_path, phase="test", label=control_label,
            macro_steps=macro_steps, config_path=config_path,
        )
    decision = decide(tests, control, require_all_gates=exam.promote.get("require_all_gates", True))
    decision.update(
        round=round_idx,
        incumbent=incumbent.version,
        play_dir=str(play_dir),
        play_gates=play_sum["gates"]["gates_passed"],
        # Round scope includes the coach's Rewrite calls, which belong to no game.
        llm_usage=usage_delta(round_before),
        jev_usage=sum_jev([play_sum, control] + [s for _, s in tests]),
    )
    (outer_dir / f"r{round_idx}_decision.json").write_text(
        json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Round {round_idx}: {decision['reason']}")
    return decision


def run_campaign(
    *,
    rounds: int,
    n_candidates: int,
    start_book: Path,
    exam_path: Path,
    run_game: GameFn,
    coach: Coach,
    outer_dir: Path,
    root: Path,
    resume: bool = False,
    macro_steps: int | None = None,
    config_path: Path | None = None,
) -> dict:
    """Run consecutive outer rounds, promoting books and accumulating memory.

    Args:
        rounds: Number of rounds to run.
        n_candidates: Candidates per round.
        start_book: Seed incumbent (usually playbooks/p1.yaml).
        exam_path: Exam YAML.
        run_game: Game driver.
        coach: Review/Rewrite wrapper.
        outer_dir: Directory holding state.json and per-round artifacts.
        root: Repository root (resume lookups).
        resume: Reuse finished games / candidate books of interrupted rounds.
        macro_steps: Override the exam step budget for every game.
        config_path: Model/settings YAML forwarded to every game.

    Returns:
        Final state: incumbent path, rounds completed, per-round decisions.
    """
    outer_dir.mkdir(parents=True, exist_ok=True)
    campaign_before = usage_snapshot()
    incumbent_path = start_book
    memory: list[str] = []
    history: list[dict] = []
    for round_idx in range(1, rounds + 1):
        decision = run_round(
            round_idx=round_idx,
            incumbent_path=incumbent_path,
            exam_path=exam_path,
            run_game=run_game,
            coach=coach,
            n_candidates=n_candidates,
            outer_dir=outer_dir,
            memory=memory,
            root=root,
            resume=resume,
            macro_steps=macro_steps,
            config_path=config_path,
        )
        history.append(decision)
        if decision["promoted_path"]:
            incumbent_path = Path(decision["promoted_path"])
        memory.append(f"round {round_idx}: {decision['reason']}")
        memory = memory[-5:]
        state = {
            "incumbent": str(incumbent_path),
            "rounds_completed": round_idx,
            "history": history,
            "llm_usage": usage_delta(campaign_before),
            "jev_usage": sum_jev(history),
        }
        (outer_dir / "state.json").write_text(
            json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return state
