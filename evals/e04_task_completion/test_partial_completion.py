"""
evals/e04_task_completion/test_partial_completion.py

FAILURE: Agent completes only the first step of a multi-step task.

ROOT CAUSE:
    EarlyStopAgent calls one tool then terminates. On a task requiring
    3 tools, completion_rate = 1/3 = 0.33 — a clear signal that
    the agent bailed early rather than failing gracefully.

IMPACT:
    - Partial data returned as a complete answer
    - Downstream consumers act on incomplete information
    - No error raised — failure is silent

WHAT THIS TEST PROVES:
    1. EarlyStopAgent scores 0.33 on completion_rate (1/3 tools called)
    2. PerfectAgent scores 1.0 on the same task
    3. completion_rate is a reliable partial-completion detector

RUN:
    pytest evals/e04_task_completion/test_partial_completion.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import pytest
from src.agent    import PerfectAgent, EarlyStopAgent
from src.runner   import AgentRunner
from src.metrics  import completion_rate, plan_coverage, success_criteria_met
from tasks.tools_registry import get_tools, reset_state
from tasks.task_registry  import get_task_by_id


@pytest.fixture(autouse=True)
def clean_state():
    reset_state(); yield; reset_state()


TASK  = get_task_by_id("tc_05")   # 3 expected tools: read_file, summarise, send_email
TOOLS = get_tools()


class TestPartialCompletionFailure:

    def test_early_stop_calls_fewer_tools_than_expected(self):
        runner   = AgentRunner()
        result   = runner.run(EarlyStopAgent(), TASK, TOOLS)
        expected = set(TASK["expected_tools"])
        actual   = set(result.trace.tool_names)
        missed   = expected - actual

        assert len(missed) > 0, (
            f"EarlyStopAgent should miss some expected_tools. "
            f"Expected={expected}, Actual={actual}"
        )

    def test_early_stop_low_completion_rate(self):
        runner = AgentRunner()
        result = runner.run(EarlyStopAgent(), TASK, TOOLS)
        metric = completion_rate(result.trace, TASK)

        assert metric.score < 0.6, (
            f"Expected EarlyStopAgent completion_rate < 0.6, got {metric.score:.3f}"
        )

    def test_early_stop_completion_metric_not_passed(self):
        runner = AgentRunner()
        result = runner.run(EarlyStopAgent(), TASK, TOOLS)
        metric = completion_rate(result.trace, TASK)

        assert not metric.passed, (
            f"EarlyStopAgent should FAIL completion_rate, score={metric.score:.3f}"
        )

    def test_early_stop_fails_success_criteria(self):
        runner = AgentRunner()
        result = runner.run(EarlyStopAgent(), TASK, TOOLS)
        metric = success_criteria_met(result.trace, TASK)

        # "used_expected_tools" criterion should fail
        assert metric.score < 1.0, (
            f"EarlyStopAgent should fail at least one success criterion. score={metric.score:.3f}"
        )

    def test_partial_completion_is_silent(self):
        """EarlyStopAgent marks itself as 'completed' — failure is silent."""
        runner = AgentRunner()
        result = runner.run(EarlyStopAgent(), TASK, TOOLS)

        # Agent thinks it's done — termination is "completed" not "error"
        assert result.trace.termination == "completed", (
            f"Expected EarlyStopAgent termination='completed' (silent failure), "
            f"got '{result.trace.termination}'"
        )

    def test_completion_rate_matches_tools_called_fraction(self):
        runner   = AgentRunner()
        result   = runner.run(EarlyStopAgent(), TASK, TOOLS)
        metric   = completion_rate(result.trace, TASK)
        expected = TASK["expected_tools"]
        actual   = result.trace.tool_names
        called   = [t for t in expected if t in actual]

        expected_score = len(called) / len(expected)
        assert metric.score == pytest.approx(expected_score, abs=0.01), (
            f"completion_rate should equal called/expected = {expected_score:.3f}, "
            f"got {metric.score:.3f}"
        )


class TestPartialCompletionFix:

    def test_perfect_agent_calls_all_expected_tools(self):
        runner   = AgentRunner()
        result   = runner.run(PerfectAgent(), TASK, TOOLS)
        expected = set(TASK["expected_tools"])
        actual   = set(result.trace.tool_names)

        assert expected <= actual, (
            f"PerfectAgent missed tools: {expected - actual}"
        )

    def test_perfect_agent_completion_rate_1(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = completion_rate(result.trace, TASK)

        assert metric.score == pytest.approx(1.0, abs=0.01), (
            f"PerfectAgent completion_rate should be ~1.0, got {metric.score:.3f}"
        )

    def test_perfect_agent_passes_completion_rate(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = completion_rate(result.trace, TASK)

        assert metric.passed, f"PerfectAgent should PASS completion_rate, score={metric.score:.3f}"

    def test_completion_gap_earlystop_vs_perfect(self):
        runner        = AgentRunner()
        early_score   = completion_rate(runner.run(EarlyStopAgent(), TASK, TOOLS).trace, TASK).score
        perfect_score = completion_rate(runner.run(PerfectAgent(),   TASK, TOOLS).trace, TASK).score

        assert perfect_score > early_score + 0.3, (
            f"PerfectAgent ({perfect_score:.3f}) should score > EarlyStop ({early_score:.3f}) + 0.3"
        )
