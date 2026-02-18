"""
src/evaluator.py

EvalSuite — the top-level harness that ties agents, tasks, tools,
the runner, and all 15 metrics into a single evaluation pipeline.

Outputs:
    TaskEvalResult   — per-task: all metric scores + overall score + pass/fail
    EvalReport       — per-agent: aggregated over all tasks
    EvalSuite.compare() — multi-agent comparison table

Usage:
    suite  = EvalSuite(tasks, tools)
    report = suite.run(agent)
    print(report.summary())

    # Compare multiple agents
    comparison = suite.compare([PerfectAgent(), ChattyAgent(), HallucinatorAgent()])
"""

from __future__ import annotations
import json
from dataclasses import dataclass, field
from typing import Optional

from src.trace    import AgentTrace
from src.runner   import AgentRunner, RunResult, RunnerConfig
from src.metrics  import run_all_metrics, MetricResult, ALL_METRICS
from src.agent    import BaseAgent


# ── Per-task result ───────────────────────────────────────────────────────────

@dataclass
class TaskEvalResult:
    """
    Evaluation of a single agent run on a single task.

    Attributes:
        task_id:        Task identifier
        task_desc:      Task description
        agent_name:     Agent that ran this task
        metrics:        Dict of metric_name → MetricResult
        overall_score:  Mean of all metric scores (0.0–1.0)
        passed:         True if overall_score >= pass_threshold
        failed_metrics: List of metric names that did not pass
        run_result:     The raw RunResult from the runner
    """
    task_id:        str
    task_desc:      str
    agent_name:     str
    metrics:        dict[str, MetricResult]
    overall_score:  float
    passed:         bool
    failed_metrics: list[str]
    run_result:     RunResult

    def scores_dict(self) -> dict[str, float]:
        return {name: r.score for name, r in self.metrics.items()}

    def summary(self) -> str:
        icon = "✅" if self.passed else "❌"
        failed_str = f" | failed: {self.failed_metrics}" if self.failed_metrics else ""
        return (
            f"{icon} [{self.task_id}] overall={self.overall_score:.3f}"
            f"{failed_str}"
        )

    def __repr__(self) -> str:
        return self.summary()


# ── Per-agent report ──────────────────────────────────────────────────────────

@dataclass
class EvalReport:
    """
    Aggregated evaluation report for one agent across all tasks.

    Attributes:
        agent_name:    Agent identifier
        task_results:  List of TaskEvalResult (one per task)
        pass_rate:     Fraction of tasks that passed
        mean_score:    Mean overall_score across all tasks
        total_tokens:  Total tokens used across all tasks
        total_cost:    Total USD cost across all tasks
    """
    agent_name:   str
    task_results: list[TaskEvalResult] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        if not self.task_results:
            return 0.0
        return sum(1 for r in self.task_results if r.passed) / len(self.task_results)

    @property
    def mean_score(self) -> float:
        if not self.task_results:
            return 0.0
        return sum(r.overall_score for r in self.task_results) / len(self.task_results)

    @property
    def total_tokens(self) -> int:
        return sum(r.run_result.trace.total_tokens for r in self.task_results)

    @property
    def total_cost(self) -> float:
        return sum(r.run_result.trace.total_cost_usd for r in self.task_results)

    def scores_by_metric(self) -> dict[str, float]:
        """Mean score per metric across all tasks."""
        if not self.task_results:
            return {}
        all_names = list(self.task_results[0].metrics.keys())
        out = {}
        for name in all_names:
            vals = [r.metrics[name].score for r in self.task_results if name in r.metrics]
            out[name] = sum(vals) / len(vals) if vals else 0.0
        return out

    def per_task_summary(self) -> str:
        lines = [f"  Per-task results for {self.agent_name}:"]
        for r in self.task_results:
            lines.append(f"    {r.summary()}")
        return "\n".join(lines)

    def summary(self) -> str:
        lines = [
            f"{'═'*60}",
            f"  EvalReport: {self.agent_name}",
            f"{'═'*60}",
            f"  Tasks:       {len(self.task_results)}",
            f"  Pass rate:   {self.pass_rate:.1%}",
            f"  Mean score:  {self.mean_score:.3f}",
            f"  Tokens:      {self.total_tokens:,}",
            f"  Cost:        ${self.total_cost:.5f}",
            f"",
            f"  Scores by metric:",
        ]
        for metric_name, score in sorted(self.scores_by_metric().items()):
            bar  = "█" * max(1, int(score * 20))
            icon = "✅" if score >= 0.7 else "❌"
            lines.append(f"  {icon}  {metric_name:<35} {score:.3f}  {bar}")
        lines.append(f"{'═'*60}")
        return "\n".join(lines)

    def to_json(self, indent: int = 2) -> str:
        data = {
            "agent_name":  self.agent_name,
            "pass_rate":   self.pass_rate,
            "mean_score":  self.mean_score,
            "total_tokens":self.total_tokens,
            "total_cost":  self.total_cost,
            "scores_by_metric": self.scores_by_metric(),
            "task_results": [
                {
                    "task_id":      r.task_id,
                    "overall_score":r.overall_score,
                    "passed":       r.passed,
                    "failed_metrics":r.failed_metrics,
                    "metrics":      r.scores_dict(),
                }
                for r in self.task_results
            ],
        }
        return json.dumps(data, indent=indent)

    def __repr__(self) -> str:
        return f"EvalReport({self.agent_name} | pass={self.pass_rate:.0%} | score={self.mean_score:.3f})"


# ── Main harness ──────────────────────────────────────────────────────────────

class EvalSuite:
    """
    Top-level evaluation harness.

    Args:
        tasks:          List of task dicts from task_registry
        tools:          Dict of tool_name → callable from tools_registry
        pass_threshold: Minimum overall_score for a task to be "passed". Default 0.7.
        runner_config:  RunnerConfig for step/loop limits. Default values apply.
    """

    def __init__(
        self,
        tasks:           list[dict],
        tools:           dict,
        pass_threshold:  float = 0.7,
        runner_config:   Optional[RunnerConfig] = None,
    ):
        self.tasks          = tasks
        self.tools          = tools
        self.pass_threshold = pass_threshold
        self.runner         = AgentRunner(runner_config or RunnerConfig())

    def evaluate_trace(
        self,
        trace:      AgentTrace,
        task:       dict,
        agent_name: str,
        run_result: RunResult,
    ) -> TaskEvalResult:
        """
        Run all 15 metrics against a trace and return a TaskEvalResult.
        """
        metric_results = run_all_metrics(trace, task)
        metrics_dict   = {r.name: r for r in metric_results}

        scores        = [r.score  for r in metric_results]
        overall_score = sum(scores) / len(scores) if scores else 0.0
        passed        = overall_score >= self.pass_threshold
        failed        = [r.name for r in metric_results if not r.passed]

        return TaskEvalResult(
            task_id=task.get("id", "unknown"),
            task_desc=task.get("description", ""),
            agent_name=agent_name,
            metrics=metrics_dict,
            overall_score=round(overall_score, 4),
            passed=passed,
            failed_metrics=failed,
            run_result=run_result,
        )

    def run(self, agent: BaseAgent) -> EvalReport:
        """
        Run agent on every task and return an EvalReport.

        Args:
            agent: Any BaseAgent subclass

        Returns:
            EvalReport aggregating all task results
        """
        report = EvalReport(agent_name=agent.name)

        for task in self.tasks:
            run_result = self.runner.run(agent, task, self.tools)
            eval_result = self.evaluate_trace(
                trace=run_result.trace,
                task=task,
                agent_name=agent.name,
                run_result=run_result,
            )
            report.task_results.append(eval_result)

        return report

    def compare(self, agents: list[BaseAgent]) -> list[EvalReport]:
        """
        Run all agents on all tasks. Return reports sorted by mean_score desc.

        Args:
            agents: List of agents to compare

        Returns:
            List of EvalReport sorted by mean_score descending
        """
        reports = [self.run(agent) for agent in agents]
        return sorted(reports, key=lambda r: r.mean_score, reverse=True)

    def print_comparison(self, agents: list[BaseAgent]):
        """Run comparison and print a leaderboard table."""
        reports = self.compare(agents)
        print(f"\n{'═'*80}")
        print(f"  AGENT EVALUATION LEADERBOARD — {len(self.tasks)} tasks, 15 metrics")
        print(f"{'═'*80}")
        print(f"  {'Agent':<25} {'Pass Rate':>10} {'Mean Score':>12} {'Tokens':>10} {'Cost':>10}")
        print(f"  {'─'*76}")
        for i, r in enumerate(reports):
            medal = ["🥇","🥈","🥉"][i] if i < 3 else f"  #{i+1}"
            print(
                f"  {medal} {r.agent_name:<22} "
                f"{r.pass_rate:>9.1%} "
                f"{r.mean_score:>12.3f} "
                f"{r.total_tokens:>10,} "
                f"${r.total_cost:>9.5f}"
            )
        print(f"{'═'*80}\n")
        return reports
