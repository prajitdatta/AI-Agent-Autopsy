"""
examples/compare_agents.py

Run all 8 agents against all 14 tasks, print the leaderboard and heatmap.
Shows how each failure mode degrades specific metric categories.

Run:
    python examples/compare_agents.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.agent import (
    PerfectAgent, WrongToolAgent, WrongArgsAgent, ChattyAgent,
    EarlyStopAgent, InfiniteLoopAgent, HallucinatorAgent, OverThinkerAgent
)
from src.evaluator import EvalSuite
from src.metrics import METRIC_CATEGORIES
from tasks.task_registry import TASKS
from tasks.tools_registry import get_tools, reset_state
from benchmarks.benchmark_runner import run_benchmark


def main():
    print("=" * 70)
    print("  AI Agent Autopsy — Full Comparison")
    print("=" * 70)

    # ── Run the full benchmark ────────────────────────────────
    print(f"\nRunning 8 agents × 14 tasks × 15 metrics = 1,680 evaluations...")
    result = run_benchmark()

    # ── Leaderboard ───────────────────────────────────────────
    result.print_leaderboard()

    # ── Metric heatmap ────────────────────────────────────────
    result.print_metric_heatmap()

    # ── Category breakdown ────────────────────────────────────
    print(f"\n{'═'*70}")
    print(f"  FAILURE MODE ANALYSIS — Which metric category each agent breaks")
    print(f"{'═'*70}")

    TOOLS = get_tools()
    suite = EvalSuite(TASKS, TOOLS)
    agents = [
        PerfectAgent(), WrongToolAgent(), WrongArgsAgent(), ChattyAgent(),
        EarlyStopAgent(), InfiniteLoopAgent(), HallucinatorAgent(), OverThinkerAgent()
    ]

    category_labels = {
        "e01_tool_calling":    "Tool Calling",
        "e02_reasoning":       "Reasoning",
        "e03_loop_control":    "Loop Control",
        "e04_task_completion": "Task Completion",
        "e05_cost":            "Cost Efficiency",
    }

    for agent in agents:
        reset_state()
        report = suite.run(agent)

        # Compute per-category averages
        all_task_metrics = {}
        for task_result in report.task_results:
            for name, mr in task_result.metrics.items():
                all_task_metrics.setdefault(name, []).append(mr.score)
        avg_metrics = {n: sum(v)/len(v) for n, v in all_task_metrics.items()}

        cat_scores = {}
        for cat_key, metric_fns in METRIC_CATEGORIES.items():
            cat_metric_names = [fn.__name__ for fn in metric_fns]
            cat_vals = [avg_metrics.get(n, 0.0) for n in cat_metric_names]
            cat_scores[cat_key] = sum(cat_vals) / len(cat_vals) if cat_vals else 0.0

        print(f"\n  {agent.name}")
        worst_cat = min(cat_scores, key=cat_scores.get)
        for cat_key, label in category_labels.items():
            score = cat_scores[cat_key]
            bar   = "█" * max(1, int(score * 15))
            icon  = "✅" if score >= 0.7 else "❌"
            flag  = " ← WEAKNESS" if cat_key == worst_cat and score < 0.8 else ""
            print(f"    {icon} {label:<20} {score:.3f}  {bar}{flag}")

    print(f"\n{'═'*70}")
    print(f"  Summary: Each agent has a predictable failure signature.")
    print(f"  Use this heatmap to identify which eval category your real agent fails.")
    print(f"{'═'*70}\n")


if __name__ == "__main__":
    main()
