"""
src/trace.py

Core data structures that represent a complete agent run.
Every metric is computed from an AgentTrace — nothing else.

Design principle: if it happened during a run, it's in the trace.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class ToolCall:
    """One tool invocation — name, args, result, success/failure."""
    tool_name:  str
    arguments:  dict[str, Any]
    result:     Any
    success:    bool
    error:      str | None = None
    latency_ms: float = 0.0

    def __repr__(self):
        icon = "✅" if self.success else "❌"
        args_str = ", ".join(f"{k}={repr(v)[:30]}" for k, v in self.arguments.items())
        result_str = repr(self.result)[:60] if self.result is not None else "None"
        return f"ToolCall({icon} {self.tool_name}({args_str}) → {result_str})"


@dataclass
class AgentStep:
    """One complete think→act→observe cycle."""
    step_index:        int
    thought:           str          # Agent reasoning before acting
    tool_call:         ToolCall | None   # None means agent chose to stop
    observation:       str          # What the agent saw after acting
    tokens_this_step:  int = 0
    cost_this_step:    float = 0.0

    @property
    def is_terminal(self) -> bool:
        return self.tool_call is None

    def __repr__(self):
        action = repr(self.tool_call) if self.tool_call else "STOP"
        return f"Step[{self.step_index}] thought='{self.thought[:50]}' | {action}"


@dataclass
class AgentTrace:
    """
    Complete record of one agent task execution.
    All evaluation metrics are derived exclusively from this object.

    Fields:
        task_id          — Unique identifier for the task
        task_desc        — Natural language task given to the agent
        steps            — Ordered list of every step taken
        final_answer     — Agent's last output / conclusion
        success          — Whether task completed normally
        termination      — How the run ended
        total_tokens     — Sum of tokens across all steps
        total_cost_usd   — Estimated API cost
        wall_ms          — Wall-clock milliseconds for entire run
        meta             — Free-form metadata (agent type, model, etc.)
    """
    task_id:        str
    task_desc:      str
    steps:          list[AgentStep] = field(default_factory=list)
    final_answer:   str = ""
    success:        bool = False
    termination:    Literal["completed", "max_steps", "loop", "error"] = "completed"
    total_tokens:   int = 0
    total_cost_usd: float = 0.0
    wall_ms:        float = 0.0
    meta:           dict = field(default_factory=dict)

    # ── Derived properties ────────────────────────────────────────────

    @property
    def num_steps(self) -> int:
        return len(self.steps)

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [s.tool_call for s in self.steps if s.tool_call is not None]

    @property
    def tool_names(self) -> list[str]:
        return [tc.tool_name for tc in self.tool_calls]

    @property
    def unique_tools(self) -> set[str]:
        return set(self.tool_names)

    @property
    def failed_calls(self) -> list[ToolCall]:
        return [tc for tc in self.tool_calls if not tc.success]

    @property
    def thoughts(self) -> list[str]:
        return [s.thought for s in self.steps]

    @property
    def num_tool_calls(self) -> int:
        return len(self.tool_calls)

    def summary(self) -> str:
        icon = "✅" if self.success else "❌"
        return (
            f"{icon} [{self.task_id}] steps={self.num_steps} "
            f"calls={self.num_tool_calls} tokens={self.total_tokens:,} "
            f"cost=${self.total_cost_usd:.5f} term={self.termination}"
        )

    def __repr__(self):
        return self.summary()
