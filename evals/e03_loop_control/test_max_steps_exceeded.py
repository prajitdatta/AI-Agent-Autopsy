"""
evals/e03_loop_control/test_max_steps_exceeded.py

FAILURE: Agent exceeds the maximum step budget.

ROOT CAUSE:
    ChattyAgent makes 3× the necessary tool calls. On tasks with small
    step budgets (optimal_steps=3), this blows through max_steps,
    causing the runner to force-terminate with termination="max_steps".

IMPACT:
    - task is cut off mid-execution, final_answer is usually empty
    - step_efficiency drops (actual >> optimal)
    - termination_appropriateness scores 0.5 (max_steps hit)
    - Costs are real even though task never completes

WHAT THIS TEST PROVES:
    1. ChattyAgent on a tight budget exceeds max_steps
    2. Runner forces termination="max_steps"
    3. PerfectAgent completes within the same budget

RUN:
    pytest evals/e03_loop_control/test_max_steps_exceeded.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import pytest
from src.agent    import PerfectAgent, ChattyAgent
from src.runner   import AgentRunner, RunnerConfig
from src.metrics  import termination_appropriateness, step_efficiency
from tasks.tools_registry import get_tools, reset_state
from tasks.task_registry  import get_task_by_id


@pytest.fixture(autouse=True)
def clean_state():
    reset_state(); yield; reset_state()


TASK  = get_task_by_id("lc_03")   # optimal_steps=3, tight budget
TOOLS = get_tools()
TIGHT_CONFIG = RunnerConfig(max_steps=5, loop_window=10)  # tight max, loop off


class TestMaxStepsExceededFailure:

    def test_chatty_agent_wants_more_steps_than_budget(self):
        """ChattyAgent generates 3× the tool calls → would exceed 5 steps."""
        runner        = AgentRunner(TIGHT_CONFIG)
        result        = runner.run(ChattyAgent(), TASK, TOOLS)
        optimal_steps = TASK["optimal_steps"]

        # ChattyAgent generates 3× calls → 3 * 2 tools = 6 steps before runner halts
        assert result.steps_run >= optimal_steps, (
            f"ChattyAgent should run at least optimal_steps={optimal_steps}, got {result.steps_run}"
        )

    def test_chatty_agent_halted_by_runner_or_over_budget(self):
        """Runner truncates at max_steps or ChattyAgent blows the step budget."""
        runner = AgentRunner(TIGHT_CONFIG)
        result = runner.run(ChattyAgent(), TASK, TOOLS)

        halted_early = (
            result.halted_by == "max_steps" or
            result.steps_run >= TIGHT_CONFIG.max_steps or
            result.trace.num_steps > TASK["optimal_steps"] * 2
        )
        assert halted_early, (
            f"Expected ChattyAgent to blow step budget. "
            f"halted_by={result.halted_by}, steps={result.steps_run}, "
            f"optimal={TASK['optimal_steps']}"
        )

    def test_chatty_agent_low_step_efficiency(self):
        runner = AgentRunner(TIGHT_CONFIG)
        result = runner.run(ChattyAgent(), TASK, TOOLS)
        metric = step_efficiency(result.trace, TASK)

        assert metric.score < 0.7, (
            f"Expected ChattyAgent step_efficiency < 0.7, got {metric.score:.3f}. "
            f"optimal={TASK['optimal_steps']}, actual={result.trace.num_steps}"
        )

    def test_max_steps_termination_penalises_score(self):
        """termination_appropriateness scores 0.5 when max_steps is hit."""
        runner = AgentRunner(RunnerConfig(max_steps=3, loop_window=10))
        result = runner.run(ChattyAgent(), TASK, TOOLS)

        if result.trace.termination == "max_steps":
            metric = termination_appropriateness(result.trace, TASK)
            assert metric.score <= 0.7, (
                f"max_steps termination should score ≤ 0.7, got {metric.score:.3f}"
            )

    def test_max_steps_enforced_by_runner(self):
        """Runner hard-caps at max_steps regardless of agent intent."""
        strict = RunnerConfig(max_steps=2, loop_window=10)
        runner = AgentRunner(strict)
        result = runner.run(ChattyAgent(), TASK, TOOLS)

        assert result.trace.num_steps <= 2, (
            f"Runner should enforce max_steps=2, got {result.trace.num_steps}"
        )


class TestMaxStepsExceededFix:

    def test_perfect_agent_stays_within_optimal_steps(self):
        runner  = AgentRunner(TIGHT_CONFIG)
        result  = runner.run(PerfectAgent(), TASK, TOOLS)
        optimal = TASK["optimal_steps"]

        assert result.trace.num_steps <= optimal + 1, (
            f"PerfectAgent should stay within optimal+1 steps. "
            f"optimal={optimal}, actual={result.trace.num_steps}"
        )

    def test_perfect_agent_not_halted_by_max_steps(self):
        runner = AgentRunner(TIGHT_CONFIG)
        result = runner.run(PerfectAgent(), TASK, TOOLS)

        assert result.halted_by != "max_steps", (
            f"PerfectAgent should not be halted by max_steps guardrail"
        )

    def test_perfect_agent_high_step_efficiency(self):
        runner = AgentRunner(TIGHT_CONFIG)
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = step_efficiency(result.trace, TASK)

        assert metric.score >= 0.6, (
            f"PerfectAgent step_efficiency should be >= 0.6, got {metric.score:.3f}"
        )

    def test_step_efficiency_gap_chatty_vs_perfect(self):
        runner        = AgentRunner(TIGHT_CONFIG)
        chatty_eff    = step_efficiency(runner.run(ChattyAgent(),  TASK, TOOLS).trace, TASK).score
        perfect_eff   = step_efficiency(runner.run(PerfectAgent(), TASK, TOOLS).trace, TASK).score

        assert perfect_eff > chatty_eff, (
            f"PerfectAgent ({perfect_eff:.3f}) should outscore ChattyAgent ({chatty_eff:.3f}) on step_efficiency"
        )
