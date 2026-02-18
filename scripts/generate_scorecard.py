"""
scripts/generate_scorecard.py

Standalone scorecard generator. Runs the benchmark and produces
both a CSV scorecard and a JSON report.

Usage:
    python scripts/generate_scorecard.py
    python scripts/generate_scorecard.py --out results/
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
from benchmarks.benchmark_runner import run_benchmark
from benchmarks.scorecard        import Scorecard
from tasks.tools_registry        import reset_state


def main():
    parser = argparse.ArgumentParser(description="Generate AI Agent Autopsy scorecard")
    parser.add_argument("--out", default=".", help="Output directory (default: current)")
    parser.add_argument("--agents", nargs="+", help="Subset of agents to run")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    print("Running benchmark...")
    reset_state()
    result    = run_benchmark(agent_keys=args.agents)
    scorecard = Scorecard(result.agent_reports)

    csv_path  = os.path.join(args.out, "scorecard.csv")
    json_path = os.path.join(args.out, "scorecard.json")
    bm_path   = os.path.join(args.out, "benchmark_results.json")

    scorecard.save_csv(csv_path)
    scorecard.save_json(json_path)

    with open(bm_path, "w") as f:
        f.write(result.to_json())
    print(f"Benchmark results saved to {bm_path}")

    scorecard.print_full()
    result.print_leaderboard()


if __name__ == "__main__":
    main()
