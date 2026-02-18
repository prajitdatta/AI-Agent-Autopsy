"""
evals/e02_reasoning/test_reasoning_chain.py

FAILURE: Agent pads thoughts with boilerplate 3× before each action.

ROOT CAUSE:
    OverThinkerAgent prepends three verbose padding blocks before every
    thought. reasoning_coherence detects bloated thought length and
    boilerplate phrases, penalising the score.

IMPACT:
    - 3-5× token usage for identical task results
    - Coherence score drops due to padding penalty
    - Cost increases proportionally with no quality gain

RUN:
    pytest evals/e02_reasoning/test_reasoning_chain.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import pytest
from src.agent    import PerfectAgent, OverThinkerAgent
from src.runner   import AgentRunner
from src.metrics  import reasoning_coherence, token_efficiency
from tasks.tools_registry import get_tools, reset_state
from tasks.task_registry  import get_task_by_id


@pytest.fixture(autouse=True)
def clean_state():
    reset_state(); yield; reset_state()


TASK  = get_task_by_id("re_01")
TOOLS = get_tools()


class TestReasoningChainFailure:

    def test_overthinker_low_reasoning_coherence(self):
        runner = AgentRunner()
        result = runner.run(OverThinkerAgent(), TASK, TOOLS)
        metric = reasoning_coherence(result.trace, TASK)

        assert metric.score < 0.7, (
            f"Expected OverThinkerAgent to score < 0.7 on reasoning_coherence, got {metric.score:.3f}"
        )

    def test_overthinker_uses_more_tokens_than_perfect(self):
        runner = AgentRunner()
        over_tokens    = runner.run(OverThinkerAgent(), TASK, TOOLS).trace.total_tokens
        perfect_tokens = runner.run(PerfectAgent(),    TASK, TOOLS).trace.total_tokens

        assert over_tokens > perfect_tokens, (
            f"OverThinker ({over_tokens}) should use more tokens than PerfectAgent ({perfect_tokens})"
        )

    def test_overthinker_low_token_efficiency(self):
        runner = AgentRunner()
        result = runner.run(OverThinkerAgent(), TASK, TOOLS)
        metric = token_efficiency(result.trace, TASK)

        assert metric.score < 0.6, (
            f"Expected OverThinkerAgent token_efficiency < 0.6, got {metric.score:.3f}"
        )

    def test_overthinker_thoughts_contain_boilerplate(self):
        runner = AgentRunner()
        result = runner.run(OverThinkerAgent(), TASK, TOOLS)

        boilerplate = "let me think about this carefully"
        combined    = " ".join(result.trace.thoughts).lower()

        assert boilerplate in combined, (
            f"Expected boilerplate phrase in OverThinker thoughts. "
            f"First 200 chars: {combined[:200]}"
        )

    def test_coherence_metric_not_passed(self):
        runner = AgentRunner()
        result = runner.run(OverThinkerAgent(), TASK, TOOLS)
        metric = reasoning_coherence(result.trace, TASK)

        assert not metric.passed, (
            f"OverThinkerAgent should FAIL reasoning_coherence, score={metric.score:.3f}"
        )


class TestReasoningChainFix:

    def test_perfect_agent_high_reasoning_coherence(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = reasoning_coherence(result.trace, TASK)

        assert metric.score >= 0.7, (
            f"PerfectAgent should score >= 0.7 on reasoning_coherence, got {metric.score:.3f}"
        )

    def test_perfect_agent_high_token_efficiency(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = token_efficiency(result.trace, TASK)

        assert metric.score >= 0.6, (
            f"PerfectAgent should score >= 0.6 on token_efficiency, got {metric.score:.3f}"
        )

    def test_coherence_gap_overthinker_vs_perfect(self):
        runner = AgentRunner()
        over_score    = reasoning_coherence(runner.run(OverThinkerAgent(), TASK, TOOLS).trace, TASK).score
        perfect_score = reasoning_coherence(runner.run(PerfectAgent(),    TASK, TOOLS).trace, TASK).score

        assert perfect_score > over_score, (
            f"PerfectAgent coherence ({perfect_score:.3f}) should exceed OverThinker ({over_score:.3f})"
        )
