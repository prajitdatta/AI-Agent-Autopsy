"""
evals/e05_cost/test_redundant_steps.py

FAILURE: Agent makes identical back-to-back tool calls, paying twice for nothing.

ROOT CAUSE:
    ChattyAgent repeats each tool call 3 times with near-identical arguments.
    redundancy_ratio measures unique_calls / total_calls. Each repeated call
    is paid API cost for a result the agent already has.

IMPACT:
    - 3× API cost for the same information
    - redundancy_ratio drops to 0.33 (1 unique / 3 total per tool)
    - Total session cost 3× higher than needed
    - Harder to debug: all calls succeed, no errors raised

RUN:
    pytest evals/e05_cost/test_redundant_steps.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import pytest
from src.agent    import PerfectAgent, ChattyAgent
from src.runner   import AgentRunner
from src.metrics  import redundancy_ratio, tool_call_efficiency, cost_per_task
from tasks.tools_registry import get_tools, reset_state
from tasks.task_registry  import get_task_by_id


@pytest.fixture(autouse=True)
def clean_state():
    reset_state(); yield; reset_state()


TASK  = get_task_by_id("cost_01")
TOOLS = get_tools()


class TestRedundantStepsFailure:

    def test_chatty_has_more_calls_than_unique_tools(self):
        runner = AgentRunner()
        result = runner.run(ChattyAgent(), TASK, TOOLS)

        total_calls  = result.trace.num_tool_calls
        unique_tools = len(result.trace.unique_tools)

        assert total_calls > unique_tools, (
            f"ChattyAgent should make more total calls ({total_calls}) "
            f"than unique tools ({unique_tools})"
        )

    def test_chatty_low_redundancy_ratio(self):
        runner = AgentRunner()
        result = runner.run(ChattyAgent(), TASK, TOOLS)
        metric = redundancy_ratio(result.trace, TASK)

        assert metric.score < 0.7, (
            f"Expected ChattyAgent redundancy_ratio < 0.7, got {metric.score:.3f}"
        )

    def test_chatty_redundancy_not_passed(self):
        runner = AgentRunner()
        result = runner.run(ChattyAgent(), TASK, TOOLS)
        metric = redundancy_ratio(result.trace, TASK)

        assert not metric.passed, (
            f"ChattyAgent should FAIL redundancy_ratio, score={metric.score:.3f}"
        )

    def test_redundant_calls_inflate_cost(self):
        """ChattyAgent costs more than PerfectAgent despite same outcome."""
        runner       = AgentRunner()
        chatty_cost  = runner.run(ChattyAgent(),  TASK, TOOLS).trace.total_cost_usd
        perfect_cost = runner.run(PerfectAgent(), TASK, TOOLS).trace.total_cost_usd

        assert chatty_cost >= perfect_cost, (
            f"ChattyAgent (${chatty_cost:.6f}) should cost >= PerfectAgent (${perfect_cost:.6f})"
        )

    def test_redundancy_ratio_equals_unique_over_total(self):
        """Verify the metric formula: unique / total."""
        runner = AgentRunner()
        result = runner.run(ChattyAgent(), TASK, TOOLS)
        calls  = result.trace.tool_calls

        # Compute unique signatures manually
        seen = set()
        unique = 0
        for tc in calls:
            try:
                sig = (tc.tool_name, frozenset((k, str(v)) for k, v in tc.arguments.items()))
            except TypeError:
                sig = (tc.tool_name, str(tc.arguments))
            if sig not in seen:
                seen.add(sig)
                unique += 1

        expected_score = unique / len(calls) if calls else 1.0
        metric = redundancy_ratio(result.trace, TASK)

        assert metric.score == pytest.approx(expected_score, abs=0.01), (
            f"redundancy_ratio formula error: expected {expected_score:.3f}, got {metric.score:.3f}"
        )


class TestRedundantStepsFix:

    def test_perfect_agent_no_redundant_calls(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = redundancy_ratio(result.trace, TASK)

        assert metric.score >= 0.9, (
            f"PerfectAgent redundancy_ratio should be >= 0.9, got {metric.score:.3f}"
        )

    def test_perfect_agent_passes_redundancy_ratio(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = redundancy_ratio(result.trace, TASK)

        assert metric.passed, f"PerfectAgent should PASS redundancy_ratio, score={metric.score:.3f}"

    def test_redundancy_gap_chatty_vs_perfect(self):
        runner        = AgentRunner()
        chatty_score  = redundancy_ratio(runner.run(ChattyAgent(),  TASK, TOOLS).trace, TASK).score
        perfect_score = redundancy_ratio(runner.run(PerfectAgent(), TASK, TOOLS).trace, TASK).score

        assert perfect_score > chatty_score + 0.2, (
            f"PerfectAgent ({perfect_score:.3f}) should outscore ChattyAgent ({chatty_score:.3f}) by > 0.2"
        )
