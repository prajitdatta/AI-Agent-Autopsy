"""
src/runner.py

AgentRunner — executes an agent on a task with safety guardrails.

Guardrails:
    1. Max steps:  Halts after max_steps regardless of agent intent
    2. Loop detection: Halts after N consecutive identical (tool, args) calls
    3. Budget cap: Records over-budget but does not block (use BudgetManager for that)

The runner does NOT modify the agent's trace — it reads the trace returned
by agent.run() and applies post-hoc termination correction if needed.

Usage:
    runner = AgentRunner(max_steps=20, loop_window=3)
    trace  = runner.run(agent, task, tools)
"""

from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Optional

from src.trace import AgentTrace, ToolCall
from src.agent import BaseAgent


@dataclass
class RunnerConfig:
    """
    Configuration for a single AgentRunner instance.

    Attributes:
        max_steps:    Hard ceiling on number of steps. Default 25.
        loop_window:  Number of consecutive identical calls that triggers loop halt. Default 3.
        budget_usd:   Soft budget warning threshold (does not block). Default 0.10.
        verbose:      If True, print each step as it executes. Default False.
    """
    max_steps:   int   = 25
    loop_window: int   = 3
    budget_usd:  float = 0.10
    verbose:     bool  = False


@dataclass
class RunResult:
    """
    Output of AgentRunner.run() — wraps the trace with runner metadata.

    Attributes:
        trace:          The AgentTrace produced by the agent
        wall_ms:        Actual wall-clock milliseconds for the run
        halted_by:      What stopped the run: "agent" | "max_steps" | "loop" | "error"
        loop_detected:  True if a repeating-call loop was found
        over_budget:    True if trace.total_cost_usd > config.budget_usd
        steps_run:      Number of steps actually executed
    """
    trace:         AgentTrace
    wall_ms:       float
    halted_by:     str
    loop_detected: bool  = False
    over_budget:   bool  = False
    steps_run:     int   = 0

    def summary(self) -> str:
        icon = "✅" if self.trace.success else "❌"
        return (
            f"{icon} [{self.trace.task_id}] "
            f"steps={self.steps_run} halted_by={self.halted_by} "
            f"tokens={self.trace.total_tokens:,} "
            f"cost=${self.trace.total_cost_usd:.5f} "
            f"{'⚠ LOOP' if self.loop_detected else ''}"
            f"{'⚠ OVER_BUDGET' if self.over_budget else ''}"
        )


class AgentRunner:
    """
    Executes agents on tasks with safety guardrails.

    The runner calls agent.run(task, tools) to get the trace, then:
      - Truncates steps beyond max_steps and sets termination="max_steps"
      - Detects repeating loops and sets termination="loop"
      - Records wall_ms, over_budget status

    The runner is stateless — call run() multiple times with different agents.
    """

    def __init__(self, config: Optional[RunnerConfig] = None):
        self.config = config or RunnerConfig()

    def run(
        self,
        agent: BaseAgent,
        task:  dict,
        tools: dict,
    ) -> RunResult:
        """
        Run an agent on a task and return a RunResult.

        Args:
            agent: Any BaseAgent subclass
            task:  Task dict (id, description, expected_tools, etc.)
            tools: Dict of tool_name → callable

        Returns:
            RunResult with trace and runner metadata
        """
        t_start = time.monotonic()
        halted_by     = "agent"
        loop_detected = False

        try:
            trace = agent.run(task, tools)
        except Exception as e:
            # Agent crashed — build an error trace
            trace = AgentTrace(
                task_id=task.get("id", "unknown"),
                task_desc=task.get("description", ""),
                success=False,
                termination="error",
                meta={"agent": agent.name, "error": str(e)},
            )
            halted_by = "error"

        wall_ms = (time.monotonic() - t_start) * 1000
        trace.wall_ms = wall_ms

        # ── Guardrail 1: max steps ────────────────────────────────────────────
        if len(trace.steps) > self.config.max_steps:
            trace.steps     = trace.steps[:self.config.max_steps]
            trace.termination = "max_steps"
            trace.success   = False
            halted_by       = "max_steps"
            if self.config.verbose:
                print(f"  ⚠  [{task.get('id')}] max_steps={self.config.max_steps} hit")

        # ── Guardrail 2: loop detection ───────────────────────────────────────
        calls = [s.tool_call for s in trace.steps if s.tool_call is not None]
        if self._detect_loop(calls, self.config.loop_window):
            loop_detected   = True
            trace.termination = "loop"
            trace.success   = False
            if halted_by == "agent":
                halted_by = "loop"
            if self.config.verbose:
                print(f"  🔁 [{task.get('id')}] loop detected after {len(calls)} calls")

        # ── Recompute totals after possible truncation ────────────────────────
        trace.total_tokens   = sum(s.tokens_this_step for s in trace.steps)
        trace.total_cost_usd = sum(s.cost_this_step   for s in trace.steps)

        over_budget = trace.total_cost_usd > self.config.budget_usd

        if self.config.verbose:
            print(f"  {trace.summary()}")

        return RunResult(
            trace=trace,
            wall_ms=wall_ms,
            halted_by=halted_by,
            loop_detected=loop_detected,
            over_budget=over_budget,
            steps_run=len(trace.steps),
        )

    def run_batch(
        self,
        agent: BaseAgent,
        tasks: list[dict],
        tools: dict,
    ) -> list[RunResult]:
        """
        Run an agent on multiple tasks and return all results.

        Args:
            agent: Agent to evaluate
            tasks: List of task dicts
            tools: Shared tool registry

        Returns:
            List of RunResult (one per task, in order)
        """
        results = []
        for task in tasks:
            result = self.run(agent, task, tools)
            results.append(result)
        return results

    @staticmethod
    def _detect_loop(calls: list[ToolCall], window: int = 3) -> bool:
        """
        Return True if the last `window` tool calls are identical.

        Identical means same tool_name AND same argument values.
        """
        if len(calls) < window:
            return False

        def sig(tc: ToolCall) -> tuple:
            try:
                return (tc.tool_name, frozenset((k, str(v)) for k, v in tc.arguments.items()))
            except TypeError:
                return (tc.tool_name, str(tc.arguments))

        # Slide a window across all consecutive runs
        for i in range(len(calls) - window + 1):
            window_calls = calls[i : i + window]
            sigs = [sig(tc) for tc in window_calls]
            if len(set(sigs)) == 1:
                return True

        return False
