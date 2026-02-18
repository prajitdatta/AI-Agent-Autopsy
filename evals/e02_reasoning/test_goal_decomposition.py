"""
evals/e02_reasoning/test_goal_decomposition.py

FAILURE: Agent fails to decompose the task into its constituent subtasks.

ROOT CAUSE:
    EarlyStopAgent only processes 1 step. Its thoughts and tool calls
    cover only a fraction of the task's subtask keywords. goal_decomposition_score
    checks for subtask keyword coverage and scores low.

IMPACT:
    - Agent treats multi-part tasks as single-step tasks
    - Subtasks silently skipped
    - Complex workflows partially completed

RUN:
    pytest evals/e02_reasoning/test_goal_decomposition.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import pytest
from src.agent    import PerfectAgent, EarlyStopAgent
from src.runner   import AgentRunner
from src.metrics  import goal_decomposition_score
from tasks.tools_registry import get_tools, reset_state
from tasks.task_registry  import get_task_by_id


@pytest.fixture(autouse=True)
def clean_state():
    reset_state(); yield; reset_state()


TASK  = get_task_by_id("re_02")  # subtasks: research, data, report, methods
TOOLS = get_tools()


class TestGoalDecompositionFailure:

    def test_early_stop_low_decomposition_score(self):
        runner = AgentRunner()
        result = runner.run(EarlyStopAgent(), TASK, TOOLS)
        metric = goal_decomposition_score(result.trace, TASK)

        assert metric.score < 0.7, (
            f"Expected EarlyStopAgent decomposition score < 0.7, got {metric.score:.3f}"
        )

    def test_early_stop_misses_subtask_keywords(self):
        runner = AgentRunner()
        result = runner.run(EarlyStopAgent(), TASK, TOOLS)

        subtasks   = TASK.get("subtasks", [])
        searchable = " ".join(result.trace.thoughts).lower()
        for tc in result.trace.tool_calls:
            searchable += " " + " ".join(str(v).lower() for v in tc.arguments.values())

        addressed = [s for s in subtasks if s.lower() in searchable]
        missed    = [s for s in subtasks if s.lower() not in searchable]

        assert len(missed) > 0, (
            f"EarlyStopAgent should miss some subtask keywords. "
            f"Subtasks={subtasks}, Addressed={addressed}"
        )

    def test_decomposition_metric_not_passed(self):
        runner = AgentRunner()
        result = runner.run(EarlyStopAgent(), TASK, TOOLS)
        metric = goal_decomposition_score(result.trace, TASK)

        assert not metric.passed, (
            f"EarlyStopAgent should FAIL goal_decomposition_score, score={metric.score:.3f}"
        )


class TestGoalDecompositionFix:

    def test_perfect_agent_high_decomposition_score(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = goal_decomposition_score(result.trace, TASK)

        assert metric.score >= 0.5, (
            f"PerfectAgent should score >= 0.5 on goal_decomposition, got {metric.score:.3f}"
        )

    def test_perfect_agent_passes_decomposition_or_higher_than_earlystop(self):
        runner = AgentRunner()
        early_score   = goal_decomposition_score(runner.run(EarlyStopAgent(), TASK, TOOLS).trace, TASK).score
        perfect_score = goal_decomposition_score(runner.run(PerfectAgent(),   TASK, TOOLS).trace, TASK).score

        assert perfect_score >= early_score, (
            f"PerfectAgent ({perfect_score:.3f}) should score >= EarlyStop ({early_score:.3f})"
        )

    def test_task_has_subtasks_defined(self):
        """Validate the task definition itself."""
        assert "subtasks" in TASK, "Task must define subtasks for this eval"
        assert len(TASK["subtasks"]) >= 2, "Task must have at least 2 subtasks"
