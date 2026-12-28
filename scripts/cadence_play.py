"""Start one Cadence Play game.

Everyday launcher around ``scripts/cadence_run.py``. Defaults to Play phase.

Examples:
    python scripts/cadence_play.py
    python scripts/cadence_play.py --macro-steps 5
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cadence_run import build_arg_parser, run_game  # noqa: E402


def main() -> None:
    """Parse CLI args and run one Play game."""
    parser = build_arg_parser()
    parser.description = __doc__.splitlines()[0]
    args = parser.parse_args()
    _run_dir, summary = run_game(
        book_path=args.book,
        exam_path=args.exam,
        phase="play",
        test_index=args.test_index,
        instance=args.instance,
        manifest_path=args.manifest,
        macro_steps=args.macro_steps,
        label=args.label,
        config_path=args.config,
    )
    printable = {
        k: v for k, v in summary.items() if k not in ("llm_usage", "completed_tasks", "failed_tasks")
    }
    print(json.dumps(printable, indent=2, ensure_ascii=False))
    print(f"LLM usage: {json.dumps(summary['llm_usage'], indent=2)}")
    print("RUN_OK" if summary["error"] is None else "RUN_FAIL")
    sys.exit(0 if summary["error"] is None else 1)


if __name__ == "__main__":
    main()
