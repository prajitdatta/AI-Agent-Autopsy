"""
scripts/run_all_evals.py

CLI entry point: runs every agent against every task,
prints the leaderboard and metric heatmap, optionally saves results.

Usage:
    python scripts/run_all_evals.py
    python scripts/run_all_evals.py --agent perfect chatty
    python scripts/run_all_evals.py --category e01_tool_calling
    python scripts/run_all_evals.py --save results.json --heatmap
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
from benchmarks.benchmark_runner import run_benchmark, ALL_AGENTS
from benchmarks.scorecard        import Scorecard
from tasks.tools_registry        import reset_state

CATEGORIES = [
    "e01_tool_calling",
    "e02_reasoning",
    "e03_loop_control",
    "e04_task_completion",
    "e05_cost",
]


def main():
    parser = argparse.ArgumentParser(
        description="ai-agent-autopsy: run LLM agent evaluation benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/run_all_evals.py
  python scripts/run_all_evals.py --agents perfect chatty hallucinator
  python scripts/run_all_evals.py --category e01_tool_calling
  python scripts/run_all_evals.py --save results/run1.json --heatmap
  python scripts/run_all_evals.py --scorecard scorecard.csv
        """,
    )
    parser.add_argument(
        "--agents", nargs="+", choices=list(ALL_AGENTS.keys()),
        help=f"Agents to benchmark. Default: all 8. Options: {list(ALL_AGENTS.keys())}"
    )
    parser.add_argument(
        "--category", choices=CATEGORIES,
        help="Run only tasks in this category"
    )
    parser.add_argument(
        "--save", metavar="PATH",
        help="Save full JSON results to this path"
    )
    parser.add_argument(
        "--scorecard", metavar="PATH",
        help="Save scorecard CSV to this path"
    )
    parser.add_argument(
        "--heatmap", action="store_true",
        help="Print the per-metric × per-agent heatmap"
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print each agent run as it happens"
    )
    args = parser.parse_args()

    print(f"\nAI Agent Autopsy — Dissecting How LLM Agents Fail")
    print(f"{'─'*50}")
    print(f"Agents:   {', '.join(args.agents or list(ALL_AGENTS.keys()))}")
    print(f"Category: {args.category or 'all (14 tasks)'}")
    print(f"Metrics:  15")
    print()

    reset_state()
    result = run_benchmark(
        agent_keys=args.agents,
        category=args.category,
        verbose=args.verbose,
        save_json=args.save,
    )
    result.print_leaderboard()

    if args.heatmap:
        result.print_metric_heatmap()

    scorecard = Scorecard(result.agent_reports)
    scorecard.print_full()

    if args.scorecard:
        scorecard.save_csv(args.scorecard)

    # Summary
    best  = scorecard.best_agent()
    worst = scorecard.worst_agent()
    gap_metric, gap_val = scorecard.biggest_gap_metric()

    print(f"  Best agent:     {best.agent_name}  (score={best.mean_score:.3f})")
    print(f"  Worst agent:    {worst.agent_name}  (score={worst.mean_score:.3f})")
    print(f"  Biggest gap:    {gap_metric}  (Δ={gap_val:.3f} between best/worst)")
    print()


if __name__ == "__main__":
    main()
