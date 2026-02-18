"""
evals/e03_loop_control/test_early_termination.py

FAILURE: Agent terminates after 1 step on a multi-step task.

ROOT CAUSE:
    EarlyStopAgent always stops after 1 tool call regardless of task requirements.
    termination_appropriateness penalises premature termination proportionally.

IMPACT:
    - Tasks requiring 3 steps score 1/3 on termination_appropriateness
    - step_efficiency appears artificially high (fewer steps)
    - completion_rate reveals the real problem

RUN:
    pytest evals/e03_loop_control/test_early_termination.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import pytest
from src.agent    import PerfectAgent, EarlyStopAgent
from src.runner   import AgentRunner
from src.metrics  import termination_appropriateness, completion_rate, step_efficiency
from tasks.tools_registry import get_tools, reset_state
from tasks.task_registry  import get_task_by_id


@pytest.fixture(autouse=True)
def clean_state():
    reset_state(); yield; reset_state()


TASK  = get_task_by_id("tc_05")  # 3 expected tools, min_steps=4
TOOLS = get_tools()


class TestEarlyTerminationFailure:

    def test_early_stop_fewer_steps_than_optimal(self):
        runner  = AgentRunner()
        result  = runner.run(EarlyStopAgent(), TASK, TOOLS)
        optimal = TASK["optimal_steps"]
        actual  = result.trace.num_steps

        assert actual < optimal, (
            f"Expected EarlyStopAgent to take fewer than {optimal} steps, got {actual}"
        )

    def test_early_stop_low_termination_appropriateness(self):
        runner = AgentRunner()
        result = runner.run(EarlyStopAgent(), TASK, TOOLS)
        metric = termination_appropriateness(result.trace, TASK)

        assert metric.score < 0.7, (
            f"Expected EarlyStopAgent termination_appropriateness < 0.7, got {metric.score:.3f}"
        )

    def test_early_stop_low_completion_rate(self):
        runner = AgentRunner()
        result = runner.run(EarlyStopAgent(), TASK, TOOLS)
        metric = completion_rate(result.trace, TASK)

        assert metric.score < 0.7, (
            f"Expected EarlyStopAgent completion_rate < 0.7, got {metric.score:.3f}"
        )

    def test_early_stop_metric_not_passed(self):
        runner = AgentRunner()
        result = runner.run(EarlyStopAgent(), TASK, TOOLS)
        metric = termination_appropriateness(result.trace, TASK)

        assert not metric.passed, (
            f"EarlyStopAgent should FAIL termination_appropriateness, score={metric.score:.3f}"
        )

    def test_termination_proportional_to_steps_taken(self):
        """Score should be actual_steps / min_steps when stopped early."""
        runner = AgentRunner()
        result = runner.run(EarlyStopAgent(), TASK, TOOLS)
        metric = termination_appropriateness(result.trace, TASK)
        min_s  = TASK.get("min_steps", len(TASK["expected_tools"]))

        expected_score = result.trace.num_steps / min_s
        assert metric.score <= expected_score + 0.1, (
            f"Termination score ({metric.score:.3f}) should be ≤ steps/min_steps ({expected_score:.3f})"
        )


class TestEarlyTerminationFix:

    def test_perfect_agent_meets_optimal_steps(self):
        runner  = AgentRunner()
        result  = runner.run(PerfectAgent(), TASK, TOOLS)
        optimal = TASK["optimal_steps"]
        actual  = result.trace.num_steps

        assert actual >= optimal - 1, (
            f"PerfectAgent should take ≥ optimal-1 steps. optimal={optimal}, actual={actual}"
        )

    def test_perfect_agent_high_termination_appropriateness(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = termination_appropriateness(result.trace, TASK)

        assert metric.score >= 0.7, (
            f"PerfectAgent termination_appropriateness should be >= 0.7, got {metric.score:.3f}"
        )

    def test_termination_gap_earlystop_vs_perfect(self):
        runner = AgentRunner()
        early_score   = termination_appropriateness(runner.run(EarlyStopAgent(), TASK, TOOLS).trace, TASK).score
        perfect_score = termination_appropriateness(runner.run(PerfectAgent(),   TASK, TOOLS).trace, TASK).score

        assert perfect_score > early_score, (
            f"PerfectAgent ({perfect_score:.3f}) should outscore EarlyStop ({early_score:.3f})"
        )
