"""Run the Cadence outer loop: Play -> Review -> Rewrite -> Test -> Promote.

Each round plays the incumbent on seed A, lets the coach rewrite N candidate
books from the trace, tests them plus an identical-copy control on the held-out
seed, and promotes only a cleanly finished candidate that strictly beats the
control. State (incumbent pointer + per-round decisions) lives in
``runs/<outer-dir>/``.

Cost: one round = 1 Play + N Test + 1 control game. Start with --rounds 1.

Example:
    python scripts/cadence_loop.py --rounds 1 --candidates 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mc_server import ROOT  # noqa: E402
from voyager_config import load_config  # noqa: E402
from cadence_run import run_game, utf8_stdio  # noqa: E402

sys.path.insert(0, str(ROOT))
voyager_root = ROOT / "third_party" / "Voyager"
if voyager_root.is_dir():
    sys.path.insert(0, str(voyager_root))
from cadence.coach import Coach  # noqa: E402
from cadence.loop import run_campaign  # noqa: E402


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--candidates", type=int, default=2)
    parser.add_argument("--start-book", type=Path, default=ROOT / "playbooks" / "p1.yaml")
    parser.add_argument("--exam", type=Path, default=ROOT / "exam" / "tech_tree_v2.yaml")
    parser.add_argument("--outer-dir", type=Path, default=ROOT / "runs" / "outer")
    parser.add_argument("--resume", action="store_true", help="reuse finished games/books of interrupted rounds")
    parser.add_argument("--macro-steps", type=int, help="override the exam step budget")
    parser.add_argument("--config", type=Path, help="model/settings YAML (default: configs/voyager.local.yaml)")
    args = parser.parse_args()

    utf8_stdio()
    cfg = load_config(args.config)
    coach = Coach(model_name=cfg.models["coach"], playbook_dir=ROOT / "playbooks")
    state = run_campaign(
        rounds=args.rounds,
        n_candidates=args.candidates,
        start_book=args.start_book,
        exam_path=args.exam,
        run_game=run_game,
        coach=coach,
        outer_dir=args.outer_dir,
        root=ROOT,
        resume=args.resume,
        macro_steps=args.macro_steps,
        config_path=args.config,
    )
    print(json.dumps({k: v for k, v in state.items() if k != "history"}, indent=2, ensure_ascii=False))
    for decision in state["history"]:
        print(f"round {decision['round']}: promoted={decision['promoted']} reason={decision['reason']}")


if __name__ == "__main__":
    main()
