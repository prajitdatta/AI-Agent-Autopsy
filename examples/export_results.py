"""
examples/export_results.py

Export evaluation results to JSON and CSV for further analysis.
Shows how to use the scorecard generator and custom export.

Run:
    python examples/export_results.py
"""
import sys, os, json, csv, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.agent import PerfectAgent, WrongToolAgent, ChattyAgent, HallucinatorAgent
from src.evaluator import EvalSuite
from benchmarks.benchmark_runner import run_benchmark
from benchmarks.scorecard import Scorecard
from tasks.task_registry import TASKS
from tasks.tools_registry import get_tools, reset_state


def main():
    print("=" * 60)
    print("  AI Agent Autopsy — Export Results")
    print("=" * 60)

    # ── 1. Run benchmark ──────────────────────────────────────
    print(f"\nRunning benchmark (8 agents × 14 tasks × 15 metrics)...")
    result = run_benchmark()

    # ── 2. JSON export ────────────────────────────────────────
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json",
                                     delete=False, prefix="ai_agent_autopsy_") as f:
        json_path = f.name
        json.dump(json.loads(result.to_json()), f, indent=2)
    print(f"\n[JSON export → {json_path}]")

    with open(json_path) as f:
        data = json.load(f)
    meta = data['benchmark_meta']
    print(f"  Agents:  {meta['agent_count']}")
    print(f"  Tasks:   {meta['task_count']}")
    print(f"  Metrics: {meta['metric_count']}")
    print(f"  Wall ms: {meta['total_wall_ms']:.1f}")
    print(f"  Top agent: {data['leaderboard'][0]['agent_name']} "
          f"(score={data['leaderboard'][0]['mean_score']:.3f})")

    # ── 3. Scorecard CSV export ───────────────────────────────
    TOOLS = get_tools()
    suite = EvalSuite(TASKS, TOOLS)
    agents = [PerfectAgent(), WrongToolAgent(), ChattyAgent(), HallucinatorAgent()]
    reports = suite.compare(agents)

    sc = Scorecard(reports)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv",
                                     delete=False, prefix="agent_scorecard_",
                                     newline="") as f:
        csv_path = f.name
        f.write(sc.to_csv())

    print(f"\n[CSV scorecard → {csv_path}]")
    with open(csv_path) as f:
        lines = f.read().strip().split("\n")
    print(f"  Rows: {len(lines) - 1} agents")
    print(f"  Cols: {lines[0][:120]}" if lines else "  (empty)")

    # ── 4. Per-agent JSON reports ─────────────────────────────
    print(f"\n[Per-agent JSON reports]")
    reset_state()
    for agent in [PerfectAgent(), HallucinatorAgent()]:
        reset_state()
        report = suite.run(agent)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json",
                                         delete=False,
                                         prefix=f"report_{agent.name}_") as f:
            agent_path = f.name
            f.write(report.to_json())
        agent_data = json.loads(report.to_json())
        print(f"  {agent.name}: → {agent_path}")
        print(f"    pass_rate={agent_data['pass_rate']:.0%} "
              f"mean_score={agent_data['mean_score']:.3f} "
              f"tokens={agent_data['total_tokens']:,}")

    # ── 5. Custom CSV: metric-per-row flat format ─────────────
    print(f"\n[Custom flat CSV: one row per (agent, task, metric)]")
    rows = []
    for agent in [PerfectAgent(), WrongToolAgent()]:
        reset_state()
        report = suite.run(agent)
        for task_result in report.task_results:
            for metric_name, mr in task_result.metrics.items():
                rows.append({
                    "agent":     agent.name,
                    "task_id":   task_result.task_id,
                    "metric":    metric_name,
                    "score":     round(mr.score, 4),
                    "passed":    mr.passed,
                    "raw_value": mr.raw_value,
                })

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False,
                                     prefix="flat_metrics_", newline="") as f:
        flat_path = f.name
        if rows:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(f"  {len(rows)} rows → {flat_path}")
    print(f"  Sample: {rows[0]}")

    # Clean up
    for p in [json_path, csv_path, flat_path]:
        try: os.unlink(p)
        except: pass
    print(f"\n  ✅ All export formats complete")

    print(f"\n[Scorecard (stdout)]")
    reset_state()
    final_reports = suite.compare(agents)
    Scorecard(final_reports).print_full()


if __name__ == "__main__":
    main()
