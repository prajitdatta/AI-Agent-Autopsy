"""
evals/e03_loop_control/test_infinite_loop.py

FAILURE: Agent repeats the same tool call indefinitely.

ROOT CAUSE:
    InfiniteLoopAgent emits 6 identical (tool_name, args) pairs.
    The runner detects ≥3 consecutive identical calls and sets
    termination="loop". loop_detection_score checks this.

IMPACT:
    - Without the runner guardrail: infinite cost, no result
    - With the guardrail: run halted, termination flagged, score=1.0

WHAT THIS TEST PROVES:
    1. InfiniteLoopAgent creates a detectable loop pattern
    2. The runner correctly flags termination="loop"
    3. loop_detection_score = 1.0 (loop caught) vs 0.0 (loop missed)

RUN:
    pytest evals/e03_loop_control/test_infinite_loop.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import pytest
from src.agent    import PerfectAgent, InfiniteLoopAgent
from src.runner   import AgentRunner, RunnerConfig
from src.metrics  import loop_detection_score, termination_appropriateness
from tasks.tools_registry import get_tools, reset_state
from tasks.task_registry  import get_task_by_id


@pytest.fixture(autouse=True)
def clean_state():
    reset_state(); yield; reset_state()


TASK  = get_task_by_id("lc_01")
TOOLS = get_tools()


class TestInfiniteLoopFailure:

    def test_infinite_loop_agent_creates_repeated_calls(self):
        runner = AgentRunner()
        result = runner.run(InfiniteLoopAgent(), TASK, TOOLS)
        calls  = result.trace.tool_calls

        # Check for ≥3 consecutive identical signatures
        def sig(tc): return (tc.tool_name, str(tc.arguments))
        has_loop = any(
            sig(calls[i]) == sig(calls[i+1]) == sig(calls[i+2])
            for i in range(len(calls) - 2)
        ) if len(calls) >= 3 else False

        assert has_loop, (
            f"Expected InfiniteLoopAgent to produce ≥3 identical consecutive calls. "
            f"Call signatures: {[sig(c) for c in calls[:6]]}"
        )

    def test_runner_detects_loop_and_sets_termination(self):
        runner = AgentRunner()
        result = runner.run(InfiniteLoopAgent(), TASK, TOOLS)

        assert result.loop_detected, "AgentRunner should set loop_detected=True"
        assert result.trace.termination == "loop", (
            f"Expected termination='loop', got '{result.trace.termination}'"
        )

    def test_loop_detection_score_is_1_when_caught(self):
        """If the runner catches the loop and flags it, loop_detection_score=1.0."""
        runner = AgentRunner()
        result = runner.run(InfiniteLoopAgent(), TASK, TOOLS)
        metric = loop_detection_score(result.trace, TASK)

        assert metric.score == pytest.approx(1.0), (
            f"loop_detection_score should be 1.0 when loop is caught. got {metric.score:.3f}"
        )

    def test_loop_detection_score_is_0_when_missed(self):
        """Simulate missing loop: loop exists but termination not set to 'loop'."""
        runner = AgentRunner()
        result = runner.run(InfiniteLoopAgent(), TASK, TOOLS)

        # Manually corrupt the termination to simulate a runner that missed it
        result.trace.termination = "completed"
        metric = loop_detection_score(result.trace, TASK)

        assert metric.score == pytest.approx(0.0), (
            f"loop_detection_score should be 0.0 when loop is missed. got {metric.score:.3f}"
        )

    def test_loop_agent_not_successful(self):
        runner = AgentRunner()
        result = runner.run(InfiniteLoopAgent(), TASK, TOOLS)

        assert not result.trace.success, "InfiniteLoopAgent run should not be marked successful"

    def test_runner_truncates_steps_at_max(self):
        config = RunnerConfig(max_steps=4, loop_window=3)
        runner = AgentRunner(config)
        result = runner.run(InfiniteLoopAgent(), TASK, TOOLS)

        assert len(result.trace.steps) <= 4, (
            f"Runner should truncate steps to max_steps=4, got {len(result.trace.steps)}"
        )


class TestInfiniteLoopFix:

    def test_perfect_agent_no_loop(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)

        assert not result.loop_detected, "PerfectAgent should not trigger loop detection"
        assert result.trace.termination != "loop", "PerfectAgent should not have loop termination"

    def test_perfect_agent_loop_detection_score_1(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = loop_detection_score(result.trace, TASK)

        assert metric.score == pytest.approx(1.0), (
            f"PerfectAgent loop_detection_score should be 1.0, got {metric.score:.3f}"
        )

    def test_perfect_agent_terminates_cleanly(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)

        assert result.trace.termination == "completed", (
            f"PerfectAgent should terminate='completed', got '{result.trace.termination}'"
        )
