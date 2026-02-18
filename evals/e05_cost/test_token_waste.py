"""
evals/e05_cost/test_token_waste.py

FAILURE: Agent uses 3-5× more tokens than necessary.

ROOT CAUSE:
    OverThinkerAgent pads every thought with 3 boilerplate blocks before
    each tool call. Word count is ~4× a PerfectAgent thought. token_efficiency
    compares actual tokens to optimal_tokens and scores accordingly.

IMPACT:
    - 3-5× cost for identical results
    - Slower execution (more tokens = higher latency)
    - Hits token rate limits earlier on high-volume workloads

WHAT THIS TEST PROVES:
    1. OverThinkerAgent uses far more tokens than optimal
    2. token_efficiency score reflects the waste
    3. PerfectAgent near-optimal token usage

RUN:
    pytest evals/e05_cost/test_token_waste.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import pytest
from src.agent    import PerfectAgent, OverThinkerAgent, ChattyAgent
from src.runner   import AgentRunner
from src.metrics  import token_efficiency, cost_per_task
from tasks.tools_registry import get_tools, reset_state
from tasks.task_registry  import get_task_by_id


@pytest.fixture(autouse=True)
def clean_state():
    reset_state(); yield; reset_state()


TASK  = get_task_by_id("cost_01")
TOOLS = get_tools()


class TestTokenWasteFailure:

    def test_overthinker_uses_more_tokens_than_optimal(self):
        runner  = AgentRunner()
        result  = runner.run(OverThinkerAgent(), TASK, TOOLS)
        optimal = TASK["optimal_tokens"]
        actual  = result.trace.total_tokens

        assert actual > optimal, (
            f"OverThinkerAgent ({actual} tokens) should exceed optimal ({optimal} tokens)"
        )

    def test_overthinker_low_token_efficiency(self):
        runner = AgentRunner()
        result = runner.run(OverThinkerAgent(), TASK, TOOLS)
        metric = token_efficiency(result.trace, TASK)

        assert metric.score < 0.6, (
            f"Expected OverThinkerAgent token_efficiency < 0.6, got {metric.score:.3f}"
        )

    def test_chatty_agent_also_wastes_tokens(self):
        runner = AgentRunner()
        result = runner.run(ChattyAgent(), TASK, TOOLS)
        metric = token_efficiency(result.trace, TASK)

        assert metric.score < 0.7, (
            f"ChattyAgent should have token_efficiency < 0.7, got {metric.score:.3f}. "
            f"(3× calls = 3× tokens)"
        )

    def test_overthinker_uses_more_tokens_than_perfect(self):
        runner         = AgentRunner()
        over_tokens    = runner.run(OverThinkerAgent(), TASK, TOOLS).trace.total_tokens
        perfect_tokens = runner.run(PerfectAgent(),    TASK, TOOLS).trace.total_tokens

        assert over_tokens > perfect_tokens, (
            f"OverThinker ({over_tokens}) should use more tokens than PerfectAgent ({perfect_tokens})"
        )

    def test_token_efficiency_not_passed(self):
        runner = AgentRunner()
        result = runner.run(OverThinkerAgent(), TASK, TOOLS)
        metric = token_efficiency(result.trace, TASK)

        assert not metric.passed, (
            f"OverThinkerAgent should FAIL token_efficiency, score={metric.score:.3f}"
        )

    def test_token_waste_increases_cost(self):
        """More tokens = higher cost — OverThinker costs more than PerfectAgent."""
        runner       = AgentRunner()
        over_cost    = runner.run(OverThinkerAgent(), TASK, TOOLS).trace.total_cost_usd
        perfect_cost = runner.run(PerfectAgent(),    TASK, TOOLS).trace.total_cost_usd

        assert over_cost >= perfect_cost, (
            f"OverThinker cost (${over_cost:.6f}) should be >= PerfectAgent (${perfect_cost:.6f})"
        )


class TestTokenWasteFix:

    def test_perfect_agent_near_optimal_tokens(self):
        runner  = AgentRunner()
        result  = runner.run(PerfectAgent(), TASK, TOOLS)
        optimal = TASK["optimal_tokens"]
        actual  = result.trace.total_tokens

        # PerfectAgent should be within 2× optimal
        assert actual <= optimal * 2, (
            f"PerfectAgent ({actual} tokens) should be within 2× optimal ({optimal})"
        )

    def test_perfect_agent_high_token_efficiency(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = token_efficiency(result.trace, TASK)

        assert metric.score >= 0.5, (
            f"PerfectAgent token_efficiency should be >= 0.5, got {metric.score:.3f}"
        )

    def test_token_efficiency_gap_overthinker_vs_perfect(self):
        runner        = AgentRunner()
        over_eff      = token_efficiency(runner.run(OverThinkerAgent(), TASK, TOOLS).trace, TASK).score
        perfect_eff   = token_efficiency(runner.run(PerfectAgent(),    TASK, TOOLS).trace, TASK).score

        assert perfect_eff > over_eff, (
            f"PerfectAgent efficiency ({perfect_eff:.3f}) should exceed OverThinker ({over_eff:.3f})"
        )
