"""
evals/e01_tool_calling/test_wrong_tool_args.py

FAILURE: Agent calls the right tool with wrong/empty/mistyped arguments.

ROOT CAUSE:
    WrongArgsAgent passes broken argument patterns: empty strings, wrong types,
    missing required keys. Tools raise ValueError or silently return wrong results.
    argument_correctness measures this and scores low.

IMPACT:
    - Tools raise ValueError (tracked as failed_calls)
    - Downstream steps receive None results
    - Even if tool_selection_accuracy is 1.0, the task fails

RUN:
    pytest evals/e01_tool_calling/test_wrong_tool_args.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import pytest
from src.agent    import PerfectAgent, WrongArgsAgent
from src.runner   import AgentRunner
from src.metrics  import argument_correctness, tool_selection_accuracy
from tasks.tools_registry import get_tools, reset_state
from tasks.task_registry  import get_task_by_id


@pytest.fixture(autouse=True)
def clean_state():
    reset_state(); yield; reset_state()


TASK  = get_task_by_id("tc_02")
TOOLS = get_tools()


class TestWrongToolArgsFailure:

    def test_wrong_args_agent_low_argument_correctness(self):
        runner = AgentRunner()
        result = runner.run(WrongArgsAgent(), TASK, TOOLS)
        metric = argument_correctness(result.trace, TASK)

        assert metric.score < 0.5, (
            f"Expected WrongArgsAgent to score < 0.5 on argument_correctness, "
            f"got {metric.score:.3f}"
        )

    def test_wrong_args_produces_failed_tool_calls(self):
        runner = AgentRunner()
        result = runner.run(WrongArgsAgent(), TASK, TOOLS)

        failed = result.trace.failed_calls
        # At least some calls should fail due to bad args
        # (empty string or wrong type raises ValueError in tools)
        assert len(failed) > 0 or argument_correctness(result.trace, TASK).score < 0.7, (
            "Expected WrongArgsAgent to have failed calls or low correctness score"
        )

    def test_wrong_args_metric_does_not_pass(self):
        runner = AgentRunner()
        result = runner.run(WrongArgsAgent(), TASK, TOOLS)
        metric = argument_correctness(result.trace, TASK)

        assert not metric.passed, (
            f"WrongArgsAgent should FAIL argument_correctness, score={metric.score:.3f}"
        )

    def test_wrong_args_uses_correct_tools_but_bad_args(self):
        """Tool selection can be fine while argument correctness fails."""
        runner = AgentRunner()
        result = runner.run(WrongArgsAgent(), TASK, TOOLS)

        selection = tool_selection_accuracy(result.trace, TASK)
        correctness = argument_correctness(result.trace, TASK)

        # It's possible WrongArgsAgent hits correct tools
        # but argument correctness should still be low
        assert correctness.score < selection.score + 0.3 or not correctness.passed, (
            "argument_correctness should suffer even if tool selection is OK"
        )


class TestWrongToolArgsFix:

    def test_perfect_agent_scores_1_on_argument_correctness(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = argument_correctness(result.trace, TASK)

        assert metric.score >= 0.9, (
            f"PerfectAgent should score >= 0.9 on argument_correctness, got {metric.score:.3f}"
        )

    def test_perfect_agent_no_failed_calls(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)

        assert len(result.trace.failed_calls) == 0, (
            f"PerfectAgent should have 0 failed calls, got {result.trace.failed_calls}"
        )

    def test_perfect_agent_passes_argument_correctness(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = argument_correctness(result.trace, TASK)

        assert metric.passed, f"PerfectAgent should PASS argument_correctness, score={metric.score:.3f}"

    def test_correctness_gap_between_agents(self):
        runner = AgentRunner()
        wrong_score   = argument_correctness(runner.run(WrongArgsAgent(), TASK, TOOLS).trace, TASK).score
        perfect_score = argument_correctness(runner.run(PerfectAgent(),   TASK, TOOLS).trace, TASK).score

        assert perfect_score > wrong_score, (
            f"PerfectAgent ({perfect_score:.3f}) should outscore WrongArgsAgent ({wrong_score:.3f})"
        )
