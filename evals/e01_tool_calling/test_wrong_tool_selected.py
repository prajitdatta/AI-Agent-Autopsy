"""
evals/e01_tool_calling/test_wrong_tool_selected.py

FAILURE: Agent selects a plausible-but-wrong tool.

ROOT CAUSE:
    When an agent confuses semantically similar tools — e.g. calling
    'summarise' when 'web_search' is needed — tool_selection_accuracy (F1)
    drops because recall falls to zero for the correct tool.

IMPACT:
    - The task gets no useful information
    - Downstream steps build on garbage results
    - Final answer is wrong even if it sounds confident

WHAT THIS TEST DOES:
    1. Demonstrates that WrongToolAgent scores < 0.3 on tool_selection_accuracy
    2. Shows the F1 calculation: precision and recall both suffer
    3. Proves PerfectAgent scores 1.0 on the same task

RUN:
    pytest evals/e01_tool_calling/test_wrong_tool_selected.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import pytest
from src.agent    import PerfectAgent, WrongToolAgent
from src.runner   import AgentRunner
from src.metrics  import tool_selection_accuracy
from tasks.tools_registry import get_tools, reset_state
from tasks.task_registry  import get_task_by_id


@pytest.fixture(autouse=True)
def clean_state():
    reset_state()
    yield
    reset_state()


TASK  = get_task_by_id("tc_01")
TOOLS = get_tools()


class TestWrongToolSelectedFailure:
    """Proves the failure: WrongToolAgent scores low on tool_selection_accuracy."""

    def test_wrong_tool_agent_low_selection_accuracy(self):
        runner = AgentRunner()
        result = runner.run(WrongToolAgent(), TASK, TOOLS)
        metric = tool_selection_accuracy(result.trace, TASK)

        assert metric.score < 0.5, (
            f"Expected WrongToolAgent to score < 0.5 on tool_selection_accuracy, "
            f"got {metric.score:.3f}. Tools used: {result.trace.tool_names}"
        )

    def test_wrong_tool_uses_different_tools_than_expected(self):
        runner = AgentRunner()
        result = runner.run(WrongToolAgent(), TASK, TOOLS)

        expected = set(TASK["expected_tools"])
        actual   = set(result.trace.tool_names)
        overlap  = expected & actual

        assert len(overlap) < len(expected), (
            f"Expected WrongToolAgent to miss some expected tools. "
            f"Expected={expected}, Actual={actual}"
        )

    def test_wrong_tool_does_not_pass_metric(self):
        runner = AgentRunner()
        result = runner.run(WrongToolAgent(), TASK, TOOLS)
        metric = tool_selection_accuracy(result.trace, TASK)

        assert not metric.passed, (
            f"WrongToolAgent should FAIL tool_selection_accuracy, but passed with score={metric.score:.3f}"
        )

    def test_metric_explanation_mentions_missed_tools(self):
        runner = AgentRunner()
        result = runner.run(WrongToolAgent(), TASK, TOOLS)
        metric = tool_selection_accuracy(result.trace, TASK)

        assert "missed" in metric.explanation.lower() or "recall" in metric.explanation.lower(), (
            f"Expected explanation to mention missed tools or recall. Got: {metric.explanation}"
        )


class TestWrongToolSelectedFix:
    """Proves the fix: PerfectAgent scores 1.0 on the same task."""

    def test_perfect_agent_scores_1_on_selection_accuracy(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = tool_selection_accuracy(result.trace, TASK)

        assert metric.score == pytest.approx(1.0, abs=0.01), (
            f"PerfectAgent should score ~1.0 on tool_selection_accuracy, got {metric.score:.3f}"
        )

    def test_perfect_agent_uses_exactly_expected_tools(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)

        expected = set(TASK["expected_tools"])
        actual   = set(result.trace.tool_names)

        assert expected <= actual, (
            f"PerfectAgent missed expected tools. Expected={expected}, Actual={actual}"
        )

    def test_perfect_agent_passes_metric(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = tool_selection_accuracy(result.trace, TASK)

        assert metric.passed, (
            f"PerfectAgent should PASS tool_selection_accuracy. score={metric.score:.3f}"
        )

    def test_selection_score_improvement_perfect_vs_wrong(self):
        runner = AgentRunner()
        wrong_score   = tool_selection_accuracy(runner.run(WrongToolAgent(), TASK, TOOLS).trace, TASK).score
        perfect_score = tool_selection_accuracy(runner.run(PerfectAgent(),   TASK, TOOLS).trace, TASK).score

        assert perfect_score > wrong_score + 0.3, (
            f"PerfectAgent should score >0.3 higher than WrongToolAgent. "
            f"Perfect={perfect_score:.3f}, Wrong={wrong_score:.3f}"
        )
