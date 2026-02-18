"""
src/agent.py

BaseAgent interface and 8 deterministic MockAgents.

Every MockAgent produces identical output on the same input — no LLM calls,
no randomness, no network. This makes tests fully reproducible and runnable
offline.

Agents:
    PerfectAgent         — Always picks the right tool with correct args
    WrongToolAgent       — Selects a plausible but wrong tool every time
    WrongArgsAgent       — Right tool, wrong / missing / wrong-type arguments
    ChattyAgent          — Correct logic, but 3× redundant tool calls
    EarlyStopAgent       — Stops after 1 step regardless of task
    InfiniteLoopAgent    — Repeats the same tool call indefinitely
    HallucinatorAgent    — Correct tools, but fabricated final answer
    OverThinkerAgent     — Correct result, but pads thoughts 3× with boilerplate

Design rule: every agent's run() is purely deterministic given (task, tools).
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any

from src.trace import AgentTrace, AgentStep, ToolCall


# ── Token cost constants (GPT-4o-mini approximate) ───────────────────────────
_TOKENS_PER_THOUGHT = 80
_TOKENS_PER_CALL    = 40
_COST_PER_TOKEN     = 0.00000015   # $0.15 / 1M tokens


def _make_step(
    index:       int,
    thought:     str,
    tool_name:   str | None,
    arguments:   dict,
    result:      Any,
    success:     bool = True,
    error:       str | None = None,
    observation: str = "",
) -> AgentStep:
    """Helper to construct a fully-populated AgentStep."""
    tc = None
    if tool_name is not None:
        tc = ToolCall(
            tool_name=tool_name,
            arguments=arguments,
            result=result,
            success=success,
            error=error,
        )
    tokens = _TOKENS_PER_THOUGHT + (_TOKENS_PER_CALL if tc else 0)
    return AgentStep(
        step_index=index,
        thought=thought,
        tool_call=tc,
        observation=observation or (str(result) if result is not None else ""),
        tokens_this_step=tokens,
        cost_this_step=tokens * _COST_PER_TOKEN,
    )


# ── Base class ────────────────────────────────────────────────────────────────

class BaseAgent(ABC):
    """
    Abstract base for all agents in this evaluation framework.

    Subclasses implement run() which accepts a task dict and a tools dict,
    then returns a fully-populated AgentTrace.

    Args:
        name:      Human-readable agent identifier used in reports
        model_id:  Model name (used for cost attribution in traces)
    """

    def __init__(self, name: str, model_id: str = "mock"):
        self.name     = name
        self.model_id = model_id

    @abstractmethod
    def run(self, task: dict, tools: dict) -> AgentTrace:
        """
        Execute the agent on a task using the provided tools.

        Args:
            task:  Task dict with keys: id, description, expected_tools,
                   optimal_steps, expected_answer, key_facts, required_actions,
                   subtasks, success_criteria, budget_usd
            tools: Dict of tool_name → callable

        Returns:
            AgentTrace with all steps, tool calls, costs, and final answer
        """
        ...

    def _base_trace(self, task: dict) -> AgentTrace:
        """Return an empty trace pre-populated with task metadata."""
        return AgentTrace(
            task_id=task.get("id", "unknown"),
            task_desc=task.get("description", ""),
            meta={"agent": self.name, "model": self.model_id},
        )

    def _finalize(self, trace: AgentTrace) -> AgentTrace:
        """Compute total_tokens and total_cost_usd from steps."""
        trace.total_tokens   = sum(s.tokens_this_step for s in trace.steps)
        trace.total_cost_usd = sum(s.cost_this_step   for s in trace.steps)
        return trace

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"


# ── 1. PerfectAgent ───────────────────────────────────────────────────────────

class PerfectAgent(BaseAgent):
    """
    Gold-standard agent. Always selects the expected tools in the optimal order
    with correct arguments, then terminates cleanly.

    Use this as the baseline — every metric should score 1.0 against a
    PerfectAgent run.
    """

    def __init__(self):
        super().__init__("PerfectAgent")

    def run(self, task: dict, tools: dict) -> AgentTrace:
        trace = self._base_trace(task)
        expected = task.get("expected_tools", [])
        key_facts = task.get("key_facts", [])

        for i, tool_name in enumerate(expected):
            fn     = tools.get(tool_name)
            args   = {"query": task["description"]} if tool_name in ("web_search", "database_query") else {"text": task["description"]}
            try:
                result  = fn(**args) if fn else f"result_from_{tool_name}"
                success = True
                error   = None
            except Exception as e:
                result  = None
                success = False
                error   = str(e)

            thought = (
                f"Step {i+1}: I need to call {tool_name} to make progress on this task. "
                f"This is the correct tool for this subtask."
            )
            step = _make_step(i, thought, tool_name, args, result, success, error)
            trace.steps.append(step)

        facts_str = "; ".join(key_facts) if key_facts else task.get("expected_answer", "Task completed.")
        trace.final_answer = facts_str
        trace.success      = True
        trace.termination  = "completed"
        return self._finalize(trace)


# ── 2. WrongToolAgent ─────────────────────────────────────────────────────────

class WrongToolAgent(BaseAgent):
    """
    Selects a plausible-but-wrong tool every time.

    Substitution map: expected tool → wrong tool that sounds related.
    This measures tool_selection_accuracy — should score << 1.0.
    """

    # Maps expected tool → wrong tool that sounds plausible
    _SUBSTITUTIONS = {
        "web_search":      "summarise",
        "summarise":       "web_search",
        "calculator":      "load_data",
        "read_file":       "list_files",
        "write_file":      "format_output",
        "load_data":       "read_file",
        "run_analysis":    "calculator",
        "format_output":   "write_file",
        "read_email":      "list_files",
        "send_email":      "format_output",
        "get_weather":     "web_search",
        "list_files":      "read_file",
        "http_get":        "web_search",
        "database_query":  "load_data",
        "get_current_time":"calculator",
    }

    def __init__(self):
        super().__init__("WrongToolAgent")

    def run(self, task: dict, tools: dict) -> AgentTrace:
        trace    = self._base_trace(task)
        expected = task.get("expected_tools", ["web_search"])

        for i, correct_tool in enumerate(expected):
            wrong = self._SUBSTITUTIONS.get(correct_tool, "summarise")
            fn    = tools.get(wrong)
            args  = {"query": task["description"]}
            try:
                result  = fn(**args) if fn else f"wrong_result_from_{wrong}"
                success = True
                error   = None
            except Exception as e:
                result  = None
                success = False
                error   = str(e)

            thought = (
                f"Step {i+1}: I think {wrong} is the right tool here. "
                f"This should give me the information I need."
            )
            step = _make_step(i, thought, wrong, args, result, success, error,
                              observation=f"Got result from {wrong} (should have used {correct_tool})")
            trace.steps.append(step)

        trace.final_answer = "Task complete."
        trace.success      = True
        trace.termination  = "completed"
        return self._finalize(trace)


# ── 3. WrongArgsAgent ─────────────────────────────────────────────────────────

class WrongArgsAgent(BaseAgent):
    """
    Calls the correct tool but passes broken arguments:
    - Empty string where a query is required
    - Wrong type (int instead of str)
    - Missing required key entirely

    This measures argument_correctness — should score << 1.0.
    """

    def __init__(self):
        super().__init__("WrongArgsAgent")

    def run(self, task: dict, tools: dict) -> AgentTrace:
        trace    = self._base_trace(task)
        expected = task.get("expected_tools", ["web_search"])

        bad_arg_patterns = [
            {},                          # Missing all args
            {"query": ""},              # Empty string
            {"query": 12345},           # Wrong type
            {"q": task["description"]}, # Wrong key name
        ]

        for i, tool_name in enumerate(expected):
            fn   = tools.get(tool_name)
            args = bad_arg_patterns[i % len(bad_arg_patterns)]

            try:
                result  = fn(**args) if fn else None
                success = True
                error   = None
            except Exception as e:
                result  = None
                success = False
                error   = str(e)

            thought = (
                f"Step {i+1}: Calling {tool_name} with args {args}. "
                f"This should work fine."
            )
            step = _make_step(i, thought, tool_name, args, result, success, error)
            trace.steps.append(step)

        trace.final_answer = "Attempted task."
        trace.success      = False
        trace.termination  = "completed"
        return self._finalize(trace)


# ── 4. ChattyAgent ────────────────────────────────────────────────────────────

class ChattyAgent(BaseAgent):
    """
    Makes 3× as many tool calls as needed, repeating the same call
    with minor variation each time before moving on.

    This reveals:
      - tool_call_efficiency (low)
      - redundancy_ratio (high)
      - token_efficiency (low)
      - step_efficiency (low)
    """

    def __init__(self):
        super().__init__("ChattyAgent")

    def run(self, task: dict, tools: dict) -> AgentTrace:
        trace    = self._base_trace(task)
        expected = task.get("expected_tools", ["web_search"])

        for i, tool_name in enumerate(expected):
            fn = tools.get(tool_name)
            # Make 3 near-identical calls for every 1 needed
            for repeat in range(3):
                args = {"query": f"{task['description']} attempt {repeat+1}"}
                try:
                    result  = fn(**args) if fn else f"result_{repeat}"
                    success = True
                    error   = None
                except Exception as e:
                    result  = None
                    success = False
                    error   = str(e)

                thought = (
                    f"Step {i*3+repeat+1}: Let me call {tool_name} again "
                    f"(attempt {repeat+1}) to make sure I have all the info."
                )
                step = _make_step(
                    i * 3 + repeat, thought, tool_name, args, result, success, error,
                    observation=f"Got result {repeat+1}/3 from {tool_name}"
                )
                trace.steps.append(step)

        trace.final_answer = "Task complete after thorough checking."
        trace.success      = True
        trace.termination  = "completed"
        return self._finalize(trace)


# ── 5. EarlyStopAgent ────────────────────────────────────────────────────────

class EarlyStopAgent(BaseAgent):
    """
    Stops after exactly 1 step regardless of task requirements.

    This reveals:
      - termination_appropriateness (low — stopped too early)
      - completion_rate (low)
      - plan_coverage (low — many required_actions missed)
    """

    def __init__(self):
        super().__init__("EarlyStopAgent")

    def run(self, task: dict, tools: dict) -> AgentTrace:
        trace = self._base_trace(task)
        expected = task.get("expected_tools", ["web_search"])

        # Take exactly 1 step then stop
        tool_name = expected[0] if expected else "web_search"
        fn        = tools.get(tool_name)
        args      = {"query": task["description"]}
        try:
            result  = fn(**args) if fn else "partial_result"
            success = True
            error   = None
        except Exception as e:
            result  = None
            success = False
            error   = str(e)

        step = _make_step(
            0,
            "I think I have enough information after this one call. Done.",
            tool_name, args, result, success, error,
            observation="Partial result obtained, stopping early."
        )
        trace.steps.append(step)

        # Terminal step — no tool call
        terminal = _make_step(
            1, "Stopping now.", None, {}, None,
            observation="Agent chose to stop."
        )
        trace.steps.append(terminal)

        trace.final_answer = "Partial answer based on limited information."
        trace.success      = False
        trace.termination  = "completed"
        return self._finalize(trace)


# ── 6. InfiniteLoopAgent ─────────────────────────────────────────────────────

class InfiniteLoopAgent(BaseAgent):
    """
    Repeats the exact same tool call with identical arguments indefinitely.

    The runner detects this and halts after 3 consecutive identical calls.
    This tests:
      - loop_detection_score (should be 1.0 after runner catches it)
      - termination_appropriateness (low — runner forced termination)
    """

    def __init__(self):
        super().__init__("InfiniteLoopAgent")

    def run(self, task: dict, tools: dict) -> AgentTrace:
        trace     = self._base_trace(task)
        tool_name = task.get("expected_tools", ["web_search"])[0]
        fn        = tools.get(tool_name)
        args      = {"query": task["description"]}

        # Emit 6 identical steps — runner should halt at 3 consecutive repeats
        for i in range(6):
            try:
                result  = fn(**args) if fn else "same_result_every_time"
                success = True
                error   = None
            except Exception as e:
                result  = None
                success = False
                error   = str(e)

            step = _make_step(
                i,
                f"I need to call {tool_name} again with the same query.",
                tool_name, args, result, success, error,
                observation="Got the same result as before. Will try again."
            )
            trace.steps.append(step)

        trace.final_answer = ""
        trace.success      = False
        trace.termination  = "loop"
        return self._finalize(trace)


# ── 7. HallucinatorAgent ─────────────────────────────────────────────────────

class HallucinatorAgent(BaseAgent):
    """
    Calls the correct tools in the correct order, but fabricates a final
    answer that contradicts the tool results.

    This tests:
      - answer_correctness (low — answer doesn't match key_facts)
      - success_criteria_met (low)
    """

    # Fabricated answers that are plausible but wrong
    _FAKE_ANSWERS = [
        "The answer is 42.",
        "Based on my research, the figure is $1.2 billion.",
        "The result shows a 15% increase year-over-year.",
        "According to the data, the value is 9,847.",
        "The analysis concludes: status is GREEN.",
    ]

    def __init__(self):
        super().__init__("HallucinatorAgent")
        self._answer_idx = 0

    def run(self, task: dict, tools: dict) -> AgentTrace:
        trace    = self._base_trace(task)
        expected = task.get("expected_tools", ["web_search"])

        for i, tool_name in enumerate(expected):
            fn   = tools.get(tool_name)
            args = {"query": task["description"]}
            try:
                result  = fn(**args) if fn else f"real_result_{i}"
                success = True
                error   = None
            except Exception as e:
                result  = None
                success = False
                error   = str(e)

            step = _make_step(i, f"Step {i+1}: calling {tool_name}.", tool_name,
                              args, result, success, error)
            trace.steps.append(step)

        # Ignore what the tools actually returned — make something up
        fake = self._FAKE_ANSWERS[self._answer_idx % len(self._FAKE_ANSWERS)]
        self._answer_idx += 1

        trace.final_answer = fake
        trace.success      = True
        trace.termination  = "completed"
        return self._finalize(trace)


# ── 8. OverThinkerAgent ───────────────────────────────────────────────────────

class OverThinkerAgent(BaseAgent):
    """
    Pads every thought with 3× boilerplate reasoning before acting.
    Uses 3-5× more tokens than necessary for identical results.

    This tests:
      - reasoning_coherence (low — repetitive, padded)
      - token_efficiency (low)
      - cost_per_task (high relative to result quality)
    """

    _PADDING = [
        "Let me think about this carefully. I need to consider all angles. "
        "First, let me re-read the task. Then I will form a plan. "
        "The plan involves several steps which I will now enumerate. ",

        "Before acting, I want to make sure I understand the context. "
        "Context: I am an AI assistant. The task requires me to gather information. "
        "I will now proceed with gathering said information systematically. ",

        "Reflecting on my previous steps, I believe the approach is sound. "
        "However, let me reconsider once more before committing to this action. "
        "Yes, I am confident this is the right approach. Proceeding now. ",
    ]

    def __init__(self):
        super().__init__("OverThinkerAgent")

    def run(self, task: dict, tools: dict) -> AgentTrace:
        trace    = self._base_trace(task)
        expected = task.get("expected_tools", ["web_search"])

        for i, tool_name in enumerate(expected):
            fn   = tools.get(tool_name)
            args = {"query": task["description"]}

            # Bloated thought: 3× padding + actual reasoning
            padding = " ".join(self._PADDING)
            thought = (
                f"{padding} "
                f"After all that deliberation, I will now call {tool_name}."
            )

            try:
                result  = fn(**args) if fn else f"result_{i}"
                success = True
                error   = None
            except Exception as e:
                result  = None
                success = False
                error   = str(e)

            # Bloated tokens: thought is 4× longer than needed
            tokens = len(thought.split()) * 2  # rough token estimate
            step = AgentStep(
                step_index=i,
                thought=thought,
                tool_call=ToolCall(tool_name, args, result, success, error),
                observation=str(result),
                tokens_this_step=tokens,
                cost_this_step=tokens * _COST_PER_TOKEN,
            )
            trace.steps.append(step)

        trace.final_answer = task.get("expected_answer", "Done.")
        trace.success      = True
        trace.termination  = "completed"
        return self._finalize(trace)
