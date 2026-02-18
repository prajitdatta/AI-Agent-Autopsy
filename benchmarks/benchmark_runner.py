"""
benchmarks/benchmark_runner.py

Full multi-agent benchmark: runs all 8 agents against all 14 tasks,
collects all 15 metrics per run, and returns a structured BenchmarkResult.

Usage:
    python benchmarks/benchmark_runner.py
    python benchmarks/benchmark_runner.py --agents perfect chatty hallucinator
    python benchmarks/benchmark_runner.py --category e01_tool_calling
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import json
import time
from dataclasses import dataclass, field

from src.agent    import (PerfectAgent, WrongToolAgent, WrongArgsAgent, ChattyAgent,
                           EarlyStopAgent, InfiniteLoopAgent, HallucinatorAgent, OverThinkerAgent)
from src.evaluator import EvalSuite, EvalReport
from src.runner    import RunnerConfig
from tasks.tools_registry import get_tools, reset_state
from tasks.task_registry  import get_tasks, get_tasks_by_category


ALL_AGENTS = {
    "perfect":      PerfectAgent,
    "wrong_tool":   WrongToolAgent,
    "wrong_args":   WrongArgsAgent,
    "chatty":       ChattyAgent,
    "early_stop":   EarlyStopAgent,
    "infinite_loop":InfiniteLoopAgent,
    "hallucinator": HallucinatorAgent,
    "overthinker":  OverThinkerAgent,
}


@dataclass
class BenchmarkResult:
    """Aggregated result of a full benchmark run."""
    agent_reports:  list[EvalReport]
    total_wall_ms:  float
    task_count:     int
    agent_count:    int
    metric_count:   int = 15

    def leaderboard(self) -> list[dict]:
        """Return agents sorted by mean_score descending."""
        rows = []
        for r in sorted(self.agent_reports, key=lambda x: x.mean_score, reverse=True):
            rows.append({
                "agent":      r.agent_name,
                "pass_rate":  round(r.pass_rate, 3),
                "mean_score": round(r.mean_score, 3),
                "tokens":     r.total_tokens,
                "cost_usd":   round(r.total_cost, 7),
            })
        return rows

    def to_json(self) -> str:
        return json.dumps({
            "benchmark_meta": {
                "agents":      self.agent_count,
                "tasks":       self.task_count,
                "metrics":     self.metric_count,
                "wall_ms":     round(self.total_wall_ms, 1),
            },
            "leaderboard":  self.leaderboard(),
            "agent_reports": [
                json.loads(r.to_json()) for r in self.agent_reports
            ],
        }, indent=2)

    def print_leaderboard(self):
        board = self.leaderboard()
        print(f"\n{'═'*72}")
        print(f"  AI AGENT AUTOPSY — BENCHMARK — {self.agent_count} agents × {self.task_count} tasks × {self.metric_count} metrics")
        print(f"{'═'*72}")
        print(f"  {'#':<3} {'Agent':<20} {'Pass%':>7} {'Score':>8} {'Tokens':>9} {'Cost USD':>11}")
        print(f"  {'─'*68}")
        medals = ["🥇", "🥈", "🥉"]
        for i, row in enumerate(board):
            medal = medals[i] if i < 3 else f"  {i+1}"
            print(
                f"  {medal} {row['agent']:<20} "
                f"{row['pass_rate']:>6.0%}  "
                f"{row['mean_score']:>8.3f}  "
                f"{row['tokens']:>8,}  "
                f"${row['cost_usd']:>10.7f}"
            )
        print(f"{'═'*72}")
        print(f"  Wall time: {self.total_wall_ms:.0f}ms\n")

    def print_metric_heatmap(self):
        """Print per-metric scores across all agents."""
        if not self.agent_reports:
            return
        from src.metrics import ALL_METRICS
        metric_names = [m.__name__ for m in ALL_METRICS]
        agents       = sorted(self.agent_reports, key=lambda r: r.mean_score, reverse=True)

        print(f"\n{'═'*90}")
        print(f"  METRIC HEATMAP (score 0.0–1.0 per metric per agent)")
        print(f"{'═'*90}")
        header = f"  {'Metric':<35}" + "".join(f"{r.agent_name[:10]:>11}" for r in agents)
        print(header)
        print(f"  {'─'*86}")

        for name in metric_names:
            row = f"  {name:<35}"
            for r in agents:
                score = r.scores_by_metric().get(name, 0.0)
                icon  = "✅" if score >= 0.7 else "❌"
                row  += f"  {icon}{score:>6.2f}  "
            print(row)
        print(f"{'═'*90}\n")


def run_benchmark(
    agent_keys:  list[str] | None = None,
    category:    str | None = None,
    verbose:     bool = False,
    save_json:   str | None = None,
) -> BenchmarkResult:
    """
    Run the full benchmark.

    Args:
        agent_keys:  List of agent names to include (default: all 8)
        category:    Restrict to one task category (default: all tasks)
        verbose:     Print each run as it happens
        save_json:   Path to save JSON results

    Returns:
        BenchmarkResult with all reports and leaderboard
    """
    reset_state()

    agents  = [ALL_AGENTS[k]() for k in (agent_keys or list(ALL_AGENTS.keys()))]
    tasks   = get_tasks_by_category(category) if category else get_tasks()
    tools   = get_tools()
    config  = RunnerConfig(max_steps=25, loop_window=3, verbose=verbose)
    suite   = EvalSuite(tasks, tools, runner_config=config)

    t_start = time.monotonic()
    reports = suite.compare(agents)
    wall_ms = (time.monotonic() - t_start) * 1000

    result = BenchmarkResult(
        agent_reports=reports,
        total_wall_ms=wall_ms,
        task_count=len(tasks),
        agent_count=len(agents),
    )

    if save_json:
        with open(save_json, "w") as f:
            f.write(result.to_json())
        print(f"Results saved to {save_json}")

    return result


def main():
    parser = argparse.ArgumentParser(description="Run AI Agent Autopsy benchmark")
    parser.add_argument("--agents",   nargs="+", choices=list(ALL_AGENTS.keys()),
                        help="Agents to benchmark (default: all)")
    parser.add_argument("--category", choices=[
        "e01_tool_calling", "e02_reasoning", "e03_loop_control",
        "e04_task_completion", "e05_cost"
    ], help="Restrict to one category")
    parser.add_argument("--verbose",  action="store_true", help="Print each run")
    parser.add_argument("--save",     metavar="PATH", help="Save JSON results to file")
    parser.add_argument("--heatmap",  action="store_true", help="Print metric heatmap")
    args = parser.parse_args()

    print(f"Running AI Agent Autopsy benchmark...")
    result = run_benchmark(
        agent_keys=args.agents,
        category=args.category,
        verbose=args.verbose,
        save_json=args.save,
    )
    result.print_leaderboard()
    if args.heatmap:
        result.print_metric_heatmap()


if __name__ == "__main__":
    main()
