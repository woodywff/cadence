"""CadenceRunner: one free-play game under the exam budget.

A ``Voyager`` subclass that keeps the Action agent, skill library and pause
behaviour, but replaces the open-ended curriculum with the Jev selector, pins
the world conditions the exam fixes (difficulty / time / strict bridge mode),
drives macro steps against the budget instead of a task list, and scores every
attempt with the program gate instead of the Critic's opinion. The Critic stays
on as a diagnostics-only text channel -- it is always called, including on JS
errors where upstream short-circuits to an empty string.

Install order matters: ``RunTrace.attach`` first, then
``install_programmatic_scorer``, so the trace records the Critic's self-report
while ``info["success"]`` carries the program verdict. The pair is what the
false-report rate is computed from.
"""

from __future__ import annotations

import re
import time
from typing import Any

from voyager import Voyager
from voyager.llm_compat import HumanMessage
from voyager.utils.json_utils import fix_and_parse_json

from cadence.exam import Exam, GateTracker, StepObservation, evaluate
from cadence.jev import JevClient
from cadence.observation import health_of, inventory_of, position_of, render_text
from cadence.planner import Planner, PlannerResult
from cadence.playbook import Playbook
from cadence.recipes import RecipeKnowledge
from cadence.selector import JevSelector

_TASK_UNSAFE = re.compile(r'[\\/:*?"<>|\s]+')


def _safe_task_name(task: str, limit: int = 60) -> str:
    """Windows-safe, length-capped task name for the event recorder's files.

    Upstream names recorder files after the raw task string; a coach-written
    goal of 100+ chars blows the 260-char Windows path limit and every step
    then dies with FileNotFoundError.

    Args:
        task: The option goal handed to Action.
        limit: Maximum characters kept.

    Returns:
        A filesystem-safe short name.
    """
    return _TASK_UNSAFE.sub("_", task).strip("_")[:limit] or "task"


# Billing / quota failures must abort the game, not be retried as failed steps:
# burning the macro-step budget on 429s produces a garbage trace.
# Contextual 429 markers: a bare "429" would also match timestamps inside
# exception paths (e.g. a recorder FileNotFoundError) and misabort a game.
_QUOTA_MARKERS = (
    "error code: 429",
    "http 429",
    "status 429",
    "quota",
    "throttling",
    "allocation",
    "arrearage",
    "insufficient balance",
    "free tier",
)


def is_quota_error(exc: BaseException) -> bool:
    """Whether an exception looks like provider billing / quota exhaustion.

    Args:
        exc: The exception raised by a model or decision-endpoint call.

    Returns:
        True when the message carries a quota / rate-limit / billing marker.
    """
    text = str(exc).lower()
    return any(marker in text for marker in _QUOTA_MARKERS)


# Item changes that force a Planner refresh ("key_item_change" trigger).
KEY_ITEMS = frozenset(
    {
        "crafting_table",
        "furnace",
        "wooden_pickaxe",
        "stone_pickaxe",
        "iron_pickaxe",
        "coal",
        "charcoal",
        "raw_iron",
        "iron_ingot",
        # Deep exam (tech_tree_v2): diamond discovery must refresh the plan.
        "diamond",
        "diamond_pickaxe",
    }
)


class CadenceRunner(Voyager):
    """Voyager with a playbook-driven inner loop and programmatic scoring.

    Attributes:
        book: The frozen playbook for this game.
        exam: The fixed ruler (budget, gates, environment).
        gates: First-achievement tracker for the exam gates.
        planner: In-game direction layer.
        macro_step: Index of the macro step in flight.
        current_plan: Latest valid Planner direction, or None.
        plan_log: One record per Planner refresh.
        trace: RunTrace, set by the entry script before scoring is installed.
        last_scoring: Verdict pair of the latest attempt.
    """

    def __init__(
        self,
        *,
        book: Playbook,
        exam: Exam,
        jev: JevClient,
        models: dict[str, str],
        mc_port: int,
        openai_api_key: str,
        server_port: int = 3000,
        ckpt_dir: str = "ckpt",
        recipes: RecipeKnowledge | None = None,
        env_wait_ticks: int = 20,
        action_agent_task_max_retries: int = 4,
        openai_request_timeout: float = 480,
    ) -> None:
        """Build the Voyager stack, then swap in the Cadence inner loop.

        Args:
            book: Loaded playbook.
            exam: Loaded exam definition.
            jev: Configured decision-model client.
            models: Chat model id per role (action / curriculum / critic / ...
                plus ``planner``).
            mc_port: Minecraft server port.
            openai_api_key: Chat API key.
            server_port: Local mineflayer bridge port.
            ckpt_dir: Checkpoint directory for this run.
            recipes: Recipe knowledge channel, or None to disable.
            env_wait_ticks: Ticks waited at the end of each bridge step.
            action_agent_task_max_retries: Drafts per macro step.
            openai_request_timeout: Per-model-call timeout. Upstream's 240 s
                kills slow models mid-generation and wastes whole macro steps;
                480 s lets them finish.
        """
        super().__init__(
            mc_port=mc_port,
            openai_api_key=openai_api_key,
            server_port=server_port,
            ckpt_dir=ckpt_dir,
            openai_api_request_timeout=openai_request_timeout,
            max_iterations=exam.macro_steps * (action_agent_task_max_retries + 1) + 10,
            env_wait_ticks=env_wait_ticks,
            action_agent_model_name=models["action"],
            action_agent_task_max_retries=action_agent_task_max_retries,
            curriculum_agent_model_name=models["curriculum"],
            curriculum_agent_qa_model_name=models["curriculum_qa"],
            critic_agent_model_name=models["critic"],
            skill_manager_model_name=models["skill"],
        )
        self.book = book
        self.exam = exam
        # Instance-level wrapper, no vendored edit: cap recorder file names.
        original_record = self.recorder.record

        def record(events: list, task: str) -> Any:
            return original_record(events, _safe_task_name(task))

        self.recorder.record = record
        chat_client = None
        if book.selector_mode == "chat":
            from voyager.llm_compat import ChatOpenAI

            chat_client = ChatOpenAI(model_name=models["action"], temperature=0, request_timeout=480)
        self.curriculum_agent = JevSelector(book, jev, recipes, chat_client=chat_client)
        self.planner = Planner(book, model_name=models["planner"])
        self.gates = GateTracker(exam)
        self.trace: Any = None
        self.macro_step = 0
        self.step_start_position: dict | None = None
        self.current_plan: PlannerResult | None = None
        self.plan_log: list[dict] = []
        self.last_scoring: dict | None = None
        self._start = 0.0
        self._recent_failures: list[dict] = []
        self._consecutive_failures = 0
        self._death = False
        self._key_item_changed = False
        self._alignments: list[bool] = []

    # ------------------------------------------------------------------
    # World conditions: pinned by the exam, not by the agent's progress.
    # ------------------------------------------------------------------

    def reset(self, task: str, context: str = "", reset_env: bool = True) -> list:
        """Start one macro step with difficulty / time pinned by the exam.

        Upstream switches to ``easy`` after 15 completed tasks and advances the
        clock every reset; both make the world a function of the agent's own
        progress. Here the exam's environment block decides, identically for
        both arms.

        Args:
            task: Option goal handed to Action.
            context: Criteria + recipe context.
            reset_env: Whether to soft-reset the bridge first.

        Returns:
            The initial Action messages.
        """
        self.action_agent_rollout_num_iter = 0
        self.task = task
        self.context = context
        if reset_env:
            self.env.reset(
                options={"mode": "soft", "wait_ticks": self.env_wait_ticks, "strict": True}
            )
        env_cfg = self.exam.environment
        difficulty = env_cfg.get("difficulty", "peaceful")
        time_of_day = int(env_cfg.get("time_of_day", 6000))
        events = self.env.step(
            f"bot.chat('/time set {time_of_day}');\nbot.chat('/difficulty {difficulty}');"
        )
        skills = self.skill_manager.retrieve_skills(query=self.context)
        system_message = self.action_agent.render_system_message(skills=skills)
        human_message = self.action_agent.render_human_message(
            events=events, code="", task=self.task, context=context, critique=""
        )
        self.messages = [system_message, human_message]
        self.conversations = []
        return self.messages

    # ------------------------------------------------------------------
    # Programmatic scoring (install AFTER RunTrace.attach).
    # ------------------------------------------------------------------

    def install_programmatic_scorer(self) -> None:
        """Replace the Critic's verdict with the option's ``done_when`` gate.

        The wrapped chain is: this scorer -> trace wrapper -> upstream Critic.
        The trace therefore keeps the Critic's self-report, while the value
        returned to ``Voyager.step`` (and thus retry / skill admission) is the
        program verdict. A stuck step is failed regardless of the gate.
        """
        critic = self.critic_agent
        original = critic.check_task_success
        runner = self

        def check_task_success(
            *, events: list, task: str, context: str, chest_observation: str, max_retries: int = 5
        ) -> tuple[bool, str]:
            option = runner.curriculum_agent.current_option
            obs = StepObservation.from_events(events, runner.step_start_position)
            stuck = any(name == "onStuck" for name, _ in events)
            passed = False
            if option is not None and option.done_when:
                passed = evaluate(option.done_when, obs) and not stuck
            self_success, critique = original(
                events=events,
                task=task,
                context=context,
                chest_observation=chest_observation,
                max_retries=max_retries,
            )
            errors = [p.get("onError") for n, p in events if n == "onError"]
            if errors and not critique:
                # Upstream returns (False, "") here without calling the model;
                # the outer loop's Review needs the diagnosis anyway.
                critique = runner._error_diagnosis(events, task, context, chest_observation, errors)
            scoring = {
                "option": option.name if option else None,
                "program_passed": passed,
                "critic_self_success": self_success,
                "stuck": stuck,
                "critique": critique,
            }
            runner.last_scoring = scoring
            if runner.trace is not None:
                runner.trace.record_scoring(scoring)
            runner.gates.update(obs, runner.macro_step, time.monotonic() - runner._start)
            return passed, critique

        critic.check_task_success = check_task_success

    def _error_diagnosis(
        self, events: list, task: str, context: str, chest_observation: str, errors: list
    ) -> str:
        """Ask the Critic model for diagnostics even when the step raised JS errors.

        Args:
            events: Attempt events (the Critic's own renderer refuses these).
            task: Option goal.
            context: Option context.
            chest_observation: Chest summary.
            errors: Raw onError texts.

        Returns:
            Critique text; the raw reply when it is not parseable JSON.
        """
        text = render_text(events, chest_observation)
        text += f"\n\nTask: {task}\n\nContext: {context}\n\nExecution errors:\n"
        text += "\n".join(str(e) for e in errors)
        messages = [self.critic_agent.render_system_message(), HumanMessage(content=text)]
        reply = self.critic_agent.llm(messages).content
        try:
            parsed = fix_and_parse_json(reply, try_to_fix_with_gpt=False)
        except Exception:  # noqa: BLE001 - keep the raw text as diagnostics
            return reply
        if isinstance(parsed, dict):
            return str(parsed.get("critique") or parsed.get("reasoning") or reply)
        return reply

    # ------------------------------------------------------------------
    # Budget-driven free play.
    # ------------------------------------------------------------------

    def learn(self, reset_env: bool = True) -> dict:
        """Play freely until the exam budget runs out (or all gates fall).

        Args:
            reset_env: Passed through to each rollout's reset.

        Returns:
            Outcome dict: tasks, skills, gates, plan statistics, stop reason.
        """
        self._start = time.monotonic()
        self.env.reset(
            options={"mode": "hard", "wait_ticks": self.env_wait_ticks, "strict": True}
        )
        self.last_events = self.env.step("")
        stop_reason = "budget_steps"
        stagnation = 0
        while self.macro_step < self.exam.macro_steps:
            if time.monotonic() - self._start >= self.exam.wall_seconds:
                stop_reason = "budget_wall"
                break
            obs_before = StepObservation.from_events(self.last_events)
            reason = self._refresh_due()
            if reason:
                self._refresh_plan(reason)
            self.step_start_position = position_of(self.last_events)
            task, context = self.curriculum_agent.propose_next_task(
                events=self.last_events,
                chest_observation=self.action_agent.render_chest_observation(),
                max_retries=5,
                plan=self.current_plan,
            )
            choice = self.curriculum_agent.last_choice or {}
            self._alignments.append(bool(choice.get("plan_aligned")))
            if self.trace is not None and choice:
                self.trace.set_selector(choice)
            print(
                f"\033[35mMacro step {self.macro_step}: {choice.get('option')} "
                f"(focus={choice.get('plan_focus')}, aligned={choice.get('plan_aligned')})\033[0m"
            )
            try:
                _, _, _, info = self.rollout(task=task, context=context, reset_env=reset_env)
            except Exception as exc:  # noqa: BLE001 - keep playing after a bridge error
                if is_quota_error(exc):
                    # Abort now so the operator can switch models; retrying would
                    # spend the whole budget on failed API calls.
                    raise
                time.sleep(3)
                info = {"task": task, "success": False}
                self.last_events = self.env.reset(
                    options={
                        "mode": "hard",
                        "wait_ticks": self.env_wait_ticks,
                        "strict": True,
                        "inventory": self.last_events[-1][1]["inventory"],
                        "equipment": self.last_events[-1][1]["status"]["equipment"],
                        "position": self.last_events[-1][1]["status"]["position"],
                    }
                )
                print(f"\033[41mRollout terminated due to error: {exc}\033[0m")
            if info["success"]:
                # Program gate passed -> admit the code as a skill (upstream parity).
                self.skill_manager.add_new_skill(info)
            obs_after = StepObservation.from_events(self.last_events, self.step_start_position)
            newly = self.gates.update(obs_after, self.macro_step, time.monotonic() - self._start)
            if newly:
                print(f"\033[32mGates achieved: {', '.join(newly)}\033[0m")
            self.curriculum_agent.update_exploration_progress(info)
            self._record_outcome(info, obs_before, obs_after)
            self.macro_step += 1
            if self.gates.all_passed():
                stop_reason = "all_gates"
                break
            # Stagnation early-stop (tightened): progress = gained a gate OR changed
            # inventory. Mere movement no longer counts, so a bot that wanders/descends
            # without gaining anything is cut after N steps instead of burning the full
            # wall budget (saves time AND tokens). 0 disables.
            if self.exam.stagnation_steps:
                progress = bool(newly) or obs_after.inventory != obs_before.inventory
                stagnation = 0 if progress else stagnation + 1
                if stagnation >= self.exam.stagnation_steps:
                    stop_reason = "stagnation"
                    print(f"\033[33mEarly-stop: {stagnation} steps without progress\033[0m")
                    break
        return {
            "completed_tasks": self.curriculum_agent.completed_tasks,
            "failed_tasks": self.curriculum_agent.failed_tasks,
            "skills": self.skill_manager.skills,
            "macro_steps": self.macro_step,
            "stop_reason": stop_reason,
            "gates": self.gates.summary(),
            "plan_refreshes": len(self.plan_log),
            "plan_alignment_rate": (
                round(sum(self._alignments) / len(self._alignments), 3) if self._alignments else None
            ),
        }

    # ------------------------------------------------------------------
    # Planner cadence.
    # ------------------------------------------------------------------

    def _refresh_due(self) -> str | None:
        """Return the trigger name when the Planner should refresh, else None."""
        cfg = self.book.planner
        if not cfg.enabled:
            return None
        if self.macro_step % max(1, cfg.every_k_steps) == 0:
            return "every_k_steps"
        if "death" in cfg.refresh_on and self._death:
            return "death"
        if "two_consecutive_failures" in cfg.refresh_on and self._consecutive_failures >= 2:
            return "two_consecutive_failures"
        if "key_item_change" in cfg.refresh_on and self._key_item_changed:
            return "key_item_change"
        return None

    def _refresh_plan(self, reason: str) -> None:
        """Call the Planner and record the direction (valid or not)."""
        chest = self.action_agent.render_chest_observation()
        recipes = self.curriculum_agent.knowledge_text(
            self.last_events, self.current_plan.focus if self.current_plan else None
        )
        observation = render_text(self.last_events, chest)
        if recipes:
            observation += "\n\n" + recipes
        failures = "\n".join(
            f"- {f['task']}: {f['critique']}" for f in self._recent_failures
        )
        result = self.planner.refresh(
            observation=observation,
            last_plan=self.current_plan.plan if self.current_plan and self.current_plan.valid else "",
            recent_failures=failures,
            recipes=recipes,
            refresh_reason=reason,
        )
        entry = {
            "macro_step": self.macro_step,
            "trigger": reason,
            "plan": result.plan,
            "focus": result.focus,
            "reason": result.reason,
            "valid": result.valid,
            "wall_seconds": result.wall_seconds,
        }
        self.plan_log.append(entry)
        if self.trace is not None:
            self.trace.record_plan(entry)
        if result.valid:
            self.current_plan = result
        self._death = False
        self._key_item_changed = False
        print(f"\033[36mPlanner ({reason}): focus={result.focus} plan={result.plan}\033[0m")

    def _record_outcome(
        self, info: dict, obs_before: StepObservation, obs_after: StepObservation
    ) -> None:
        """Update the failure streak and the refresh triggers after a macro step."""
        if info["success"]:
            self._consecutive_failures = 0
        else:
            self._consecutive_failures += 1
            critique = (self.last_scoring or {}).get("critique", "")
            self._recent_failures.append({"task": info["task"], "critique": critique[:300]})
            self._recent_failures = self._recent_failures[-3:]
        before, after = obs_before.inventory, obs_after.inventory
        # Tech-tree materials count as key items too: acquiring logs / planks /
        # sticks changes what the next step should be, so the plan must refresh.
        self._key_item_changed = any(
            after.get(k, 0) != before.get(k, 0)
            for k in set(before) | set(after)
            if k in KEY_ITEMS or k.endswith(("_log", "_planks")) or k == "stick"
        )
        self._death = health_of(self.last_events) <= 0
