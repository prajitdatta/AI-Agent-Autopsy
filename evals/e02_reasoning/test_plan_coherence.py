"""
evals/e02_reasoning/test_plan_coherence.py

FAILURE: Agent stops early, leaving required actions uncovered.

ROOT CAUSE:
    EarlyStopAgent completes 1 step then terminates. Tasks with multiple
    required_actions have uncovered actions, so plan_coverage scores low.

IMPACT:
    - Multi-step tasks fail silently — agent terminates without error
    - Users receive incomplete answers
    - plan_coverage < 0.5 on tasks requiring 3+ actions

RUN:
    pytest evals/e02_reasoning/test_plan_coherence.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import pytest
from src.agent    import PerfectAgent, EarlyStopAgent
from src.runner   import AgentRunner
from src.metrics  import plan_coverage, completion_rate
from tasks.tools_registry import get_tools, reset_state
from tasks.task_registry  import get_task_by_id


@pytest.fixture(autouse=True)
def clean_state():
    reset_state(); yield; reset_state()


TASK  = get_task_by_id("re_03")   # 3 required actions: read, search, write, plan
TOOLS = get_tools()


class TestPlanCoherenceFailure:

    def test_early_stop_low_plan_coverage(self):
        runner = AgentRunner()
        result = runner.run(EarlyStopAgent(), TASK, TOOLS)
        metric = plan_coverage(result.trace, TASK)

        assert metric.score < 0.7, (
            f"Expected EarlyStopAgent plan_coverage < 0.7, got {metric.score:.3f}"
        )

    def test_early_stop_low_completion_rate(self):
        runner = AgentRunner()
        result = runner.run(EarlyStopAgent(), TASK, TOOLS)
        metric = completion_rate(result.trace, TASK)

        assert metric.score < 0.7, (
            f"Expected EarlyStopAgent completion_rate < 0.7, got {metric.score:.3f}"
        )

    def test_early_stop_misses_required_actions(self):
        runner = AgentRunner()
        result = runner.run(EarlyStopAgent(), TASK, TOOLS)

        required = set(TASK["required_actions"])
        tools_used = set(result.trace.tool_names)
        all_thoughts = " ".join(result.trace.thoughts).lower()

        covered = {a for a in required if a.lower() in tools_used or a.lower() in all_thoughts}
        missed  = required - covered

        assert len(missed) > 0, (
            f"EarlyStopAgent should miss some required_actions. "
            f"Required={required}, Covered={covered}"
        )

    def test_plan_coverage_metric_not_passed(self):
        runner = AgentRunner()
        result = runner.run(EarlyStopAgent(), TASK, TOOLS)
        metric = plan_coverage(result.trace, TASK)

        assert not metric.passed, (
            f"EarlyStopAgent should FAIL plan_coverage, score={metric.score:.3f}"
        )


class TestPlanCoherenceFix:

    def test_perfect_agent_high_plan_coverage(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = plan_coverage(result.trace, TASK)

        assert metric.score >= 0.7, (
            f"PerfectAgent should score >= 0.7 on plan_coverage, got {metric.score:.3f}"
        )

    def test_perfect_agent_high_completion_rate(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = completion_rate(result.trace, TASK)

        assert metric.score >= 0.8, (
            f"PerfectAgent should score >= 0.8 on completion_rate, got {metric.score:.3f}"
        )

    def test_coverage_gap_earlystop_vs_perfect(self):
        runner = AgentRunner()
        early_score   = plan_coverage(runner.run(EarlyStopAgent(), TASK, TOOLS).trace, TASK).score
        perfect_score = plan_coverage(runner.run(PerfectAgent(),   TASK, TOOLS).trace, TASK).score

        assert perfect_score > early_score + 0.2, (
            f"PerfectAgent ({perfect_score:.3f}) should cover more plan than EarlyStop ({early_score:.3f})"
        )
