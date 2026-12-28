"""Run one Cadence free-play game (Play or Test) against the local server.

The book supplies direction (Planner) and choices (menu selection); the exam
supplies the budget, the pinned world conditions and the scoring gates. Every
game starts from the same world template for its seed, so repeated runs are
comparable. Output: ``runs/cadence_<phase>/<timestamp>/`` with ``ckpt/``,
``trace/`` and ``summary.json`` (gates, plan statistics, LLM usage).

``run_game`` is also the outer loop's game driver (scripts/cadence_loop.py).
The patched Voyager fork is expected at ``third_party/Voyager``.

Example:
    python scripts/cadence_run.py --macro-steps 3
    python scripts/cadence_play.py
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mc_server import (  # noqa: E402
    MC_DIR,
    ROOT,
    Manifest,
    ServerProcess,
    build_world_template,
    restore_world,
    setup_instance,
)
from voyager_config import load_config  # noqa: E402

sys.path.insert(0, str(ROOT))
VOYAGER_ROOT = ROOT / "third_party" / "Voyager"
if VOYAGER_ROOT.is_dir():
    sys.path.insert(0, str(VOYAGER_ROOT))
try:
    import voyager  # noqa: F401
except ImportError:
    sys.exit(
        "Patched Voyager fork not found. Place it at third_party/Voyager "
        "and install its requirements. See README.md."
    )
from cadence.exam import Exam  # noqa: E402
from cadence.jev import JevClient  # noqa: E402
from cadence.playbook import Playbook  # noqa: E402
from cadence.recipes import RecipeKnowledge  # noqa: E402
from cadence.runner import CadenceRunner, is_quota_error  # noqa: E402
from cadence.trace import RunTrace  # noqa: E402


def port_open(port: int) -> bool:
    """Return True if something listens on ``127.0.0.1:port``."""
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def free_port(port: int) -> None:
    """Kill any process still listening on ``port`` (Windows / Unix).

    Leftover mineflayer bridges from a crashed run otherwise cause
    ``EADDRINUSE`` on the next start.
    """
    if not port_open(port):
        return
    if os.name == "nt":
        cmd = (
            f"$c=Get-NetTCPConnection -LocalPort {port} -ErrorAction SilentlyContinue;"
            f"if($c){{$c.OwningProcess|Sort-Object -Unique|%{{Stop-Process -Id $_ -Force -EA 0}}}}"
        )
        subprocess.call(["powershell", "-NoProfile", "-Command", cmd])
    else:
        subprocess.call(f"fuser -k {port}/tcp", shell=True)
    time.sleep(1)
    if port_open(port):
        sys.exit(f"Port {port} is still in use; free it and retry.")


def utf8_stdio() -> None:
    """Force UTF-8 stdout/stderr so Windows GBK consoles cannot kill a game.

    Coach / Critic text may contain characters GBK cannot encode; a plain
    ``print`` then raises UnicodeEncodeError inside a rollout and wastes the
    macro step. Idempotent; safe on streams without ``reconfigure``.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _partial_result(runner: CadenceRunner, stop_reason: str) -> dict:
    """Outcome fields learn() would have returned, when the game aborts early.

    Args:
        runner: The game in progress.
        stop_reason: Why the loop stopped (``quota``, ``error``, ``interrupted``).

    Returns:
        The two summary fields that otherwise stay empty if learn() raises.
    """
    alignments = getattr(runner, "_alignments", []) or []
    rate = round(sum(bool(item) for item in alignments) / len(alignments), 3) if alignments else None
    return {"stop_reason": stop_reason, "plan_alignment_rate": rate}


def run_game(
    *,
    book_path: Path,
    exam_path: Path,
    phase: str = "play",
    test_index: int = 0,
    instance: str | None = None,
    manifest_path: Path | None = None,
    macro_steps: int | None = None,
    label: str | None = None,
    config_path: Path | None = None,
) -> tuple[Path, dict]:
    """Play one game and return its run directory and summary.

    Args:
        book_path: Playbook YAML for this game.
        exam_path: Exam YAML (budget, gates, seeds, environment).
        phase: ``play`` (seed A) or ``test`` (held-out seed).
        test_index: Which held-out seed to use in Test.
        instance: Server instance name; defaults to ``cadence-<seed>``.
        manifest_path: Version manifest; defaults to 1.19.
        macro_steps: Override the exam step budget (pilots).
        label: Provenance label for trace/meta.json.
        config_path: Model/settings YAML; defaults to configs/voyager.local.yaml.

    Returns:
        Tuple of (run directory, summary dict). ``summary["error"]`` is None on
        a clean finish; gates may still be unachieved -- that is a valid outcome.
    """
    from voyager.llm_compat import usage_delta, usage_snapshot

    utf8_stdio()
    cfg = load_config(config_path)
    usage_before = usage_snapshot()
    exam = Exam.load(exam_path)
    if macro_steps:
        exam = replace(exam, macro_steps=macro_steps)
    book = Playbook.load(book_path, predicates=set(exam.predicates))
    seed = exam.play_seed if phase == "play" else exam.test_seeds[test_index]
    instance = instance or f"cadence-{seed}"
    label = label or f"cadence_{phase}_{book.version}"

    recipes_path = ROOT / "minecraft" / "recipes-1.19.json"
    if not recipes_path.is_file():
        sys.exit(f"Missing {recipes_path}.")
    recipes = RecipeKnowledge.load(recipes_path)

    # Microseconds + PID avoid run_dir collisions when 2 games start in the same second.
    run_dir = ROOT / "runs" / f"cadence_{phase}" / (
        datetime.now().strftime("%Y%m%d-%H%M%S-%f") + f"-p{os.getpid()}"
    )
    run_dir.mkdir(parents=True)
    print(cfg.describe())
    print(f"Book: {book.version} ({book_path})  Exam: {exam.id}  Phase: {phase}")
    print(f"Seed: {seed}  Instance: {instance}  Budget: {exam.macro_steps} steps / {exam.wall_seconds}s")
    print(f"Run dir: {run_dir}")

    # Same world template every game; the seed is pinned into server.properties.
    manifest = Manifest.load(manifest_path or MC_DIR / "manifests" / "1.19.yaml")
    setup_instance(manifest, instance, cfg.mc_port, extra_properties={"level-seed": seed})
    if not restore_world(instance):
        print("No world template yet; generating a fresh world (~80 s) ...")
        build_world_template(instance)
        restore_world(instance)

    free_port(cfg.server_port)
    server = None
    if not port_open(cfg.mc_port):
        print(f"Starting server instance {instance!r} ...")
        server = ServerProcess(instance, echo=False)
        if not server.wait_ready(600):
            server.stop()
            sys.exit("Server failed to start; see minecraft/instances/<name>/logs/latest.log")

    # Voyager writes ./logs relative to the working directory.
    prev_cwd = Path.cwd()
    os.chdir(run_dir)
    jev = JevClient(base_url=cfg.jev_base_url, api_key=cfg.jev_api_key, model=cfg.jev_model)
    runner = CadenceRunner(
        book=book,
        exam=exam,
        jev=jev,
        models=cfg.models,
        mc_port=cfg.mc_port,
        openai_api_key=cfg.api_key,
        server_port=cfg.server_port,
        ckpt_dir=str(run_dir / "ckpt"),
        recipes=recipes,
    )
    trace = RunTrace(
        run_dir,
        {
            "label": label,
            "phase": phase,
            "seed": seed,
            "instance": instance,
            "book_version": book.version,
            "book_path": str(book_path),
            "exam_id": exam.id,
            "models": cfg.models,
            "jev_model": cfg.jev_model,
            "embedding_model": cfg.embedding_model,
            "macro_steps": exam.macro_steps,
            "wall_seconds": exam.wall_seconds,
            "strict": True,
            "mc_port": cfg.mc_port,
        },
    )
    # Order matters: trace first so it records the Critic's self-report, then
    # the program scorer whose verdict drives retries and skill admission.
    trace.attach(runner)
    runner.trace = trace
    runner.install_programmatic_scorer()

    error = None
    result: dict = {}
    start = time.monotonic()
    try:
        result = runner.learn()
    except KeyboardInterrupt:
        error = "interrupted"
        result = _partial_result(runner, "interrupted")
    except Exception as exc:  # noqa: BLE001 - record and still summarize
        error = f"{type(exc).__name__}: {exc}"
        result = _partial_result(runner, "quota" if is_quota_error(exc) else "error")
        raise
    finally:
        seconds = time.monotonic() - start
        summary = {
            "label": label,
            "phase": phase,
            "seed": seed,
            "instance": instance,
            "book": book.version,
            "exam": exam.id,
            "models": cfg.models,
            "jev_model": cfg.jev_model,
            "embedding_model": cfg.embedding_model,
            "macro_steps_run": runner.macro_step,
            "macro_steps_budget": exam.macro_steps,
            "stop_reason": result.get("stop_reason"),
            "wall_seconds": round(seconds, 1),
            "completed_tasks": runner.curriculum_agent.completed_tasks,
            "failed_tasks": runner.curriculum_agent.failed_tasks,
            "skills": sorted(runner.skill_manager.skills),
            "skill_vectordb_count": runner.skill_manager.vectordb._collection.count(),
            "gates": runner.gates.summary(),
            "plan_refreshes": len(runner.plan_log),
            "plan_alignment_rate": result.get("plan_alignment_rate"),
            # Scope delta, not process cumulative: the outer loop runs several
            # games in one process and each game must carry only its own cost.
            "llm_usage": usage_delta(usage_before),
            "usage_scope": "game",
            "jev_usage": dict(jev.stats),
            "error": error,
        }
        trace.close()
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        try:
            runner.close()
        except Exception as exc:  # noqa: BLE001 - cleanup must not mask the run error
            print(f"Cleanup warning: {exc}")
        if server:
            server.stop()
        os.chdir(prev_cwd)
    return run_dir, summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the shared CLI for ``cadence_run`` and ``cadence_play``.

    Returns:
        Parser with Play/Test options.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--book", type=Path, default=ROOT / "playbooks" / "p1.yaml")
    parser.add_argument("--exam", type=Path, default=ROOT / "exam" / "tech_tree_v2.yaml")
    parser.add_argument("--phase", choices=("play", "test"), default="play")
    parser.add_argument("--test-index", type=int, default=0, help="which held-out seed for Test")
    parser.add_argument("--instance", help="server instance (default: cadence-<seed>)")
    parser.add_argument("--manifest", type=Path, default=MC_DIR / "manifests" / "1.19.yaml")
    parser.add_argument("--macro-steps", type=int, help="override the exam budget (pilot runs)")
    parser.add_argument("--label", help="provenance label written into trace/meta.json")
    parser.add_argument("--config", type=Path, help="model/settings YAML (default: configs/voyager.local.yaml)")
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    args = build_arg_parser().parse_args(argv)

    run_dir, summary = run_game(
        book_path=args.book,
        exam_path=args.exam,
        phase=args.phase,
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
