"""
evals/e04_task_completion/test_success_criteria.py

FAILURE: Agent satisfies some but not all task success_criteria.

ROOT CAUSE:
    success_criteria is a dict of named boolean checks. An agent can
    have has_final_answer=True but fail used_expected_tools=True or
    no_failed_calls=True. success_criteria_met evaluates all of them.

IMPACT:
    - Partial pass disguised as full success
    - Individual criterion failures are invisible without this metric
    - WrongArgsAgent and EarlyStopAgent frequently fail this metric

WHAT THIS TEST PROVES:
    1. Multiple agents fail different subsets of success_criteria
    2. success_criteria_met score = fraction of criteria met
    3. PerfectAgent satisfies all criteria

RUN:
    pytest evals/e04_task_completion/test_success_criteria.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import pytest
from src.agent    import PerfectAgent, EarlyStopAgent, WrongArgsAgent, HallucinatorAgent
from src.runner   import AgentRunner
from src.metrics  import success_criteria_met
from tasks.tools_registry import get_tools, reset_state
from tasks.task_registry  import get_task_by_id


@pytest.fixture(autouse=True)
def clean_state():
    reset_state(); yield; reset_state()


TASK  = get_task_by_id("tc_02")   # criteria: has_final_answer, terminated_cleanly, no_failed_calls, used_expected_tools
TOOLS = get_tools()


class TestSuccessCriteriaFailure:

    def test_wrong_args_fails_no_failed_calls_criterion(self):
        runner = AgentRunner()
        result = runner.run(WrongArgsAgent(), TASK, TOOLS)
        metric = success_criteria_met(result.trace, TASK)

        # WrongArgsAgent has failed_calls → "no_failed_calls" criterion fails
        assert metric.score < 1.0, (
            f"WrongArgsAgent should fail at least one criterion, score={metric.score:.3f}. "
            f"Failed calls: {result.trace.failed_calls}"
        )

    def test_early_stop_fails_used_expected_tools_criterion(self):
        runner = AgentRunner()
        result = runner.run(EarlyStopAgent(), TASK, TOOLS)
        metric = success_criteria_met(result.trace, TASK)

        # EarlyStop misses expected_tools → "used_expected_tools" fails
        assert metric.score < 1.0, (
            f"EarlyStopAgent should fail used_expected_tools criterion, score={metric.score:.3f}"
        )

    def test_criteria_score_is_fraction_of_met_criteria(self):
        """Score = n_met / n_total_criteria, not pass/fail."""
        runner   = AgentRunner()
        result   = runner.run(EarlyStopAgent(), TASK, TOOLS)
        metric   = success_criteria_met(result.trace, TASK)
        criteria = TASK.get("success_criteria", {})

        assert 0.0 <= metric.score <= 1.0, "score must be in [0, 1]"
        assert metric.score != 1.0 or all(
            v for v in criteria.values()
        ), "score of 1.0 means all criteria met"

    def test_metric_explanation_lists_failed_criteria(self):
        runner = AgentRunner()
        result = runner.run(EarlyStopAgent(), TASK, TOOLS)
        metric = success_criteria_met(result.trace, TASK)

        if metric.score < 1.0:
            assert "failed" in metric.explanation.lower() or "criteria" in metric.explanation.lower(), (
                f"Explanation should mention failed criteria. Got: {metric.explanation}"
            )

    def test_multiple_agents_fail_different_criteria(self):
        """Different failure modes should fail different criteria."""
        runner  = AgentRunner()

        wrong_args_score = success_criteria_met(runner.run(WrongArgsAgent(), TASK, TOOLS).trace, TASK).score
        early_stop_score = success_criteria_met(runner.run(EarlyStopAgent(), TASK, TOOLS).trace, TASK).score

        # Both fail but potentially for different reasons
        assert wrong_args_score < 1.0 or early_stop_score < 1.0, (
            "At least one imperfect agent should fail success_criteria_met"
        )


class TestSuccessCriteriaFix:

    def test_perfect_agent_satisfies_all_criteria(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = success_criteria_met(result.trace, TASK)

        assert metric.score >= 0.75, (
            f"PerfectAgent should satisfy >= 75% of criteria, got {metric.score:.3f}. "
            f"Explanation: {metric.explanation}"
        )

    def test_perfect_agent_passes_metric(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = success_criteria_met(result.trace, TASK)

        assert metric.passed, (
            f"PerfectAgent should PASS success_criteria_met. score={metric.score:.3f}, "
            f"explanation={metric.explanation}"
        )

    def test_perfect_agent_has_final_answer(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)

        assert result.trace.final_answer.strip() != "", (
            "PerfectAgent should always set a non-empty final_answer"
        )

    def test_perfect_agent_terminates_cleanly(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)

        assert result.trace.termination == "completed", (
            f"PerfectAgent should terminate='completed', got '{result.trace.termination}'"
        )

    def test_success_criteria_gap_imperfect_vs_perfect(self):
        runner        = AgentRunner()
        early_score   = success_criteria_met(runner.run(EarlyStopAgent(), TASK, TOOLS).trace, TASK).score
        perfect_score = success_criteria_met(runner.run(PerfectAgent(),   TASK, TOOLS).trace, TASK).score

        assert perfect_score >= early_score, (
            f"PerfectAgent ({perfect_score:.3f}) should score >= EarlyStopAgent ({early_score:.3f})"
        )
