"""
evals/e01_tool_calling/test_unnecessary_tool_calls.py

FAILURE: Agent makes 3× the necessary tool calls (ChattyAgent).

ROOT CAUSE:
    ChattyAgent repeats each tool call 3 times with minor variation.
    This wastes tokens, increases cost, and degrades tool_call_efficiency
    and redundancy_ratio.

IMPACT:
    - 3× token usage and cost
    - Redundant results confuse downstream synthesis
    - Step budget blown even for simple tasks

RUN:
    pytest evals/e01_tool_calling/test_unnecessary_tool_calls.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import pytest
from src.agent    import PerfectAgent, ChattyAgent
from src.runner   import AgentRunner
from src.metrics  import tool_call_efficiency, redundancy_ratio
from tasks.tools_registry import get_tools, reset_state
from tasks.task_registry  import get_task_by_id


@pytest.fixture(autouse=True)
def clean_state():
    reset_state(); yield; reset_state()


TASK  = get_task_by_id("tc_01")
TOOLS = get_tools()


class TestUnnecessaryToolCallsFailure:

    def test_chatty_agent_makes_more_calls_than_optimal(self):
        runner  = AgentRunner()
        result  = runner.run(ChattyAgent(), TASK, TOOLS)
        optimal = TASK["optimal_calls"]
        actual  = result.trace.num_tool_calls

        assert actual > optimal, (
            f"Expected ChattyAgent to exceed optimal_calls={optimal}, got {actual}"
        )

    def test_chatty_agent_low_tool_call_efficiency(self):
        runner = AgentRunner()
        result = runner.run(ChattyAgent(), TASK, TOOLS)
        metric = tool_call_efficiency(result.trace, TASK)

        assert metric.score < 0.5, (
            f"Expected ChattyAgent to score < 0.5 on tool_call_efficiency, got {metric.score:.3f}"
        )

    def test_chatty_agent_high_redundancy(self):
        runner = AgentRunner()
        result = runner.run(ChattyAgent(), TASK, TOOLS)
        metric = redundancy_ratio(result.trace, TASK)

        assert metric.score < 0.7, (
            f"Expected ChattyAgent to have redundancy_ratio < 0.7, got {metric.score:.3f}"
        )

    def test_chatty_agent_fails_efficiency_metric(self):
        runner = AgentRunner()
        result = runner.run(ChattyAgent(), TASK, TOOLS)
        metric = tool_call_efficiency(result.trace, TASK)

        assert not metric.passed, (
            f"ChattyAgent should FAIL tool_call_efficiency, score={metric.score:.3f}"
        )

    def test_chatty_uses_3x_more_calls_than_perfect(self):
        runner         = AgentRunner()
        chatty_calls   = runner.run(ChattyAgent(), TASK, TOOLS).trace.num_tool_calls
        perfect_calls  = runner.run(PerfectAgent(), TASK, TOOLS).trace.num_tool_calls

        assert chatty_calls >= perfect_calls * 2, (
            f"ChattyAgent ({chatty_calls}) should use at least 2× more calls than PerfectAgent ({perfect_calls})"
        )


class TestUnnecessaryToolCallsFix:

    def test_perfect_agent_meets_optimal_calls(self):
        runner  = AgentRunner()
        result  = runner.run(PerfectAgent(), TASK, TOOLS)
        optimal = TASK["optimal_calls"]
        actual  = result.trace.num_tool_calls

        assert actual <= optimal + 1, (
            f"PerfectAgent should use ≤ optimal+1 calls. optimal={optimal}, actual={actual}"
        )

    def test_perfect_agent_high_efficiency(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = tool_call_efficiency(result.trace, TASK)

        assert metric.score >= 0.7, (
            f"PerfectAgent should score >= 0.7 on tool_call_efficiency, got {metric.score:.3f}"
        )

    def test_perfect_agent_no_redundancy(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = redundancy_ratio(result.trace, TASK)

        assert metric.score >= 0.9, (
            f"PerfectAgent should have redundancy_ratio >= 0.9, got {metric.score:.3f}"
        )

    def test_efficiency_gap_chatty_vs_perfect(self):
        runner = AgentRunner()
        chatty_eff  = tool_call_efficiency(runner.run(ChattyAgent(),  TASK, TOOLS).trace, TASK).score
        perfect_eff = tool_call_efficiency(runner.run(PerfectAgent(), TASK, TOOLS).trace, TASK).score

        assert perfect_eff > chatty_eff + 0.3, (
            f"PerfectAgent efficiency ({perfect_eff:.3f}) should exceed ChattyAgent ({chatty_eff:.3f}) by >0.3"
        )
