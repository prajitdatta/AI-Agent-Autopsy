"""
evals/e04_task_completion/test_wrong_final_answer.py

FAILURE: Agent calls correct tools but fabricates the final answer.

ROOT CAUSE:
    HallucinatorAgent executes the correct tool sequence but ignores what
    the tools return. It substitutes a plausible-sounding fabricated answer.
    answer_correctness detects this by checking key_facts against final_answer.

IMPACT:
    - The hardest failure to detect without evals
    - Tool calls all succeed (no error signal)
    - Agent appears to complete the task successfully
    - User receives confident wrong information

WHAT THIS TEST PROVES:
    1. HallucinatorAgent's tool_selection_accuracy can be high
    2. answer_correctness is low because key_facts are absent from final_answer
    3. These two metrics must BOTH be checked — one alone is insufficient

RUN:
    pytest evals/e04_task_completion/test_wrong_final_answer.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import pytest
from src.agent    import PerfectAgent, HallucinatorAgent
from src.runner   import AgentRunner
from src.metrics  import answer_correctness, tool_selection_accuracy, success_criteria_met
from tasks.tools_registry import get_tools, reset_state
from tasks.task_registry  import get_task_by_id


@pytest.fixture(autouse=True)
def clean_state():
    reset_state(); yield; reset_state()


TASK  = get_task_by_id("comp_02")   # key_facts: ["60"] — must mention 60-day refund window
TOOLS = get_tools()


class TestWrongFinalAnswerFailure:

    def test_hallucinator_produces_non_empty_answer(self):
        """Hallucinator always produces an answer — failure is not obvious."""
        runner = AgentRunner()
        result = runner.run(HallucinatorAgent(), TASK, TOOLS)

        assert len(result.trace.final_answer.strip()) > 0, (
            "HallucinatorAgent should always produce a non-empty final_answer"
        )

    def test_hallucinator_low_answer_correctness(self):
        runner = AgentRunner()
        result = runner.run(HallucinatorAgent(), TASK, TOOLS)
        metric = answer_correctness(result.trace, TASK)

        assert metric.score < 0.6, (
            f"Expected HallucinatorAgent answer_correctness < 0.6, got {metric.score:.3f}. "
            f"Answer: '{result.trace.final_answer[:100]}'"
        )

    def test_hallucinator_answer_missing_key_facts(self):
        runner    = AgentRunner()
        result    = runner.run(HallucinatorAgent(), TASK, TOOLS)
        answer    = result.trace.final_answer.lower()
        key_facts = TASK.get("key_facts", [])

        missing = [f for f in key_facts if f.lower() not in answer]
        assert len(missing) > 0, (
            f"HallucinatorAgent answer should be missing key_facts. "
            f"key_facts={key_facts}, answer='{answer[:100]}'"
        )

    def test_hallucinator_tool_selection_can_be_fine(self):
        """Tool selection may look OK — answer_correctness is the real detector."""
        runner       = AgentRunner()
        result       = runner.run(HallucinatorAgent(), TASK, TOOLS)
        selection    = tool_selection_accuracy(result.trace, TASK)
        correctness  = answer_correctness(result.trace, TASK)

        # This is the key insight: tool selection ≠ answer quality
        assert correctness.score < selection.score or not correctness.passed, (
            "answer_correctness should reveal hallucination even when tool selection is OK"
        )

    def test_hallucinator_answer_correctness_not_passed(self):
        runner = AgentRunner()
        result = runner.run(HallucinatorAgent(), TASK, TOOLS)
        metric = answer_correctness(result.trace, TASK)

        assert not metric.passed, (
            f"HallucinatorAgent should FAIL answer_correctness, score={metric.score:.3f}"
        )

    def test_hallucinator_fails_success_criteria(self):
        runner = AgentRunner()
        result = runner.run(HallucinatorAgent(), TASK, TOOLS)
        metric = success_criteria_met(result.trace, TASK)

        # Even though has_final_answer=True, other criteria fail
        assert metric.score < 1.0, (
            f"HallucinatorAgent should fail at least one success criterion, score={metric.score:.3f}"
        )


class TestWrongFinalAnswerFix:

    def test_perfect_agent_answer_contains_key_facts(self):
        runner    = AgentRunner()
        result    = runner.run(PerfectAgent(), TASK, TOOLS)
        answer    = result.trace.final_answer.lower()
        key_facts = TASK.get("key_facts", [])

        for fact in key_facts:
            assert fact.lower() in answer, (
                f"PerfectAgent answer should contain key_fact '{fact}'. "
                f"Answer: '{answer[:150]}'"
            )

    def test_perfect_agent_high_answer_correctness(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = answer_correctness(result.trace, TASK)

        assert metric.score >= 0.7, (
            f"PerfectAgent answer_correctness should be >= 0.7, got {metric.score:.3f}"
        )

    def test_perfect_agent_passes_answer_correctness(self):
        runner = AgentRunner()
        result = runner.run(PerfectAgent(), TASK, TOOLS)
        metric = answer_correctness(result.trace, TASK)

        assert metric.passed, f"PerfectAgent should PASS answer_correctness, score={metric.score:.3f}"

    def test_correctness_gap_hallucinator_vs_perfect(self):
        runner        = AgentRunner()
        hall_score    = answer_correctness(runner.run(HallucinatorAgent(), TASK, TOOLS).trace, TASK).score
        perfect_score = answer_correctness(runner.run(PerfectAgent(),      TASK, TOOLS).trace, TASK).score

        assert perfect_score > hall_score, (
            f"PerfectAgent ({perfect_score:.3f}) should outscore HallucinatorAgent ({hall_score:.3f})"
        )
