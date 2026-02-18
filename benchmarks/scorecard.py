"""
benchmarks/scorecard.py

Scorecard — generates a structured per-agent, per-category report
from an EvalReport or BenchmarkResult.

Usage:
    from benchmarks.scorecard import Scorecard
    from benchmarks.benchmark_runner import run_benchmark

    result    = run_benchmark()
    scorecard = Scorecard(result.agent_reports)
    scorecard.print_full()
    scorecard.save_csv("scorecard.csv")
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import csv
import io
import json
from src.evaluator import EvalReport
from src.metrics   import METRIC_CATEGORIES


class Scorecard:
    """
    Generates per-agent, per-category, per-metric scorecards.

    Args:
        reports: List of EvalReport (one per agent)
    """

    CATEGORIES = list(METRIC_CATEGORIES.keys())

    def __init__(self, reports: list[EvalReport]):
        self.reports = sorted(reports, key=lambda r: r.mean_score, reverse=True)

    # ── Category scores ───────────────────────────────────────────────────────

    def category_scores(self, report: EvalReport) -> dict[str, float]:
        """Mean score per category for one agent."""
        by_metric = report.scores_by_metric()
        out = {}
        for cat, metric_fns in METRIC_CATEGORIES.items():
            names  = [fn.__name__ for fn in metric_fns]
            vals   = [by_metric.get(n, 0.0) for n in names]
            out[cat] = round(sum(vals) / len(vals), 3) if vals else 0.0
        return out

    def all_category_scores(self) -> dict[str, dict[str, float]]:
        """Dict of {agent_name: {category: score}}."""
        return {r.agent_name: self.category_scores(r) for r in self.reports}

    # ── Print methods ─────────────────────────────────────────────────────────

    def print_full(self):
        """Print the complete scorecard to stdout."""
        self._print_overview()
        self._print_category_table()
        self._print_metric_detail()

    def _print_overview(self):
        print(f"\n{'═'*65}")
        print(f"  AI AGENT AUTOPSY — SCORECARD")
        print(f"{'═'*65}")
        print(f"  {'Agent':<22} {'Overall':>9} {'Pass%':>7} {'Tokens':>9} {'Cost':>10}")
        print(f"  {'─'*61}")
        for r in self.reports:
            bar = "█" * max(1, int(r.mean_score * 20))
            print(
                f"  {r.agent_name:<22} "
                f"{r.mean_score:>9.3f} "
                f"{r.pass_rate:>6.0%}  "
                f"{r.total_tokens:>8,}  "
                f"${r.total_cost:>9.7f}  {bar}"
            )
        print(f"{'═'*65}\n")

    def _print_category_table(self):
        cat_short = {
            "e01_tool_calling":    "E01:Tools",
            "e02_reasoning":       "E02:Reason",
            "e03_loop_control":    "E03:Loop",
            "e04_task_completion": "E04:Task",
            "e05_cost":            "E05:Cost",
        }
        print(f"\n  CATEGORY BREAKDOWN")
        header = f"  {'Agent':<22}" + "".join(f"{cat_short[c]:>12}" for c in self.CATEGORIES)
        print(header)
        print(f"  {'─'*{22 + 12*len(self.CATEGORIES)}}")

        for r in self.reports:
            cats = self.category_scores(r)
            row  = f"  {r.agent_name:<22}"
            for cat in self.CATEGORIES:
                score = cats.get(cat, 0.0)
                icon  = "✅" if score >= 0.7 else "❌"
                row  += f"  {icon}{score:>6.2f}  "
            print(row)
        print()

    def _print_metric_detail(self):
        print(f"  METRIC DETAIL (mean across all tasks)")
        print(f"  {'Metric':<35}" + "".join(f"{r.agent_name[:9]:>10}" for r in self.reports))
        print(f"  {'─'*{35 + 10*len(self.reports)}}")

        all_metric_names = sorted(self.reports[0].scores_by_metric().keys()) if self.reports else []
        for metric_name in all_metric_names:
            row = f"  {metric_name:<35}"
            for r in self.reports:
                score = r.scores_by_metric().get(metric_name, 0.0)
                row  += f"  {score:>7.3f} "
            print(row)
        print()

    # ── Export ────────────────────────────────────────────────────────────────

    def to_csv(self) -> str:
        """Export scorecard as CSV string."""
        output = io.StringIO()
        cat_names = self.CATEGORIES

        fieldnames = (
            ["agent", "overall_score", "pass_rate", "total_tokens", "total_cost_usd"]
            + cat_names
            + list(self.reports[0].scores_by_metric().keys() if self.reports else [])
        )
        writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()

        for r in self.reports:
            cats      = self.category_scores(r)
            by_metric = r.scores_by_metric()
            row = {
                "agent":           r.agent_name,
                "overall_score":   round(r.mean_score, 4),
                "pass_rate":       round(r.pass_rate, 4),
                "total_tokens":    r.total_tokens,
                "total_cost_usd":  round(r.total_cost, 7),
                **{cat: cats.get(cat, 0.0) for cat in cat_names},
                **{name: round(score, 4) for name, score in by_metric.items()},
            }
            writer.writerow(row)

        return output.getvalue()

    def save_csv(self, path: str):
        with open(path, "w") as f:
            f.write(self.to_csv())
        print(f"Scorecard saved to {path}")

    def to_json(self) -> str:
        """Export full scorecard as JSON."""
        data = {
            "agents": [
                {
                    "agent_name":      r.agent_name,
                    "overall_score":   round(r.mean_score, 4),
                    "pass_rate":       round(r.pass_rate, 4),
                    "total_tokens":    r.total_tokens,
                    "total_cost_usd":  round(r.total_cost, 7),
                    "category_scores": self.category_scores(r),
                    "metric_scores":   {k: round(v, 4) for k, v in r.scores_by_metric().items()},
                }
                for r in self.reports
            ]
        }
        return json.dumps(data, indent=2)

    def save_json(self, path: str):
        with open(path, "w") as f:
            f.write(self.to_json())
        print(f"Scorecard saved to {path}")

    # ── Comparisons ───────────────────────────────────────────────────────────

    def best_agent(self) -> EvalReport:
        """Return the agent with the highest mean_score."""
        return self.reports[0] if self.reports else None

    def worst_agent(self) -> EvalReport:
        """Return the agent with the lowest mean_score."""
        return self.reports[-1] if self.reports else None

    def biggest_gap_metric(self) -> tuple[str, float]:
        """
        Find the metric with the largest score gap between best and worst agent.
        Returns (metric_name, gap_value).
        """
        if len(self.reports) < 2:
            return ("", 0.0)
        best_scores  = self.reports[0].scores_by_metric()
        worst_scores = self.reports[-1].scores_by_metric()
        gaps = {name: abs(best_scores.get(name, 0) - worst_scores.get(name, 0))
                for name in best_scores}
        return max(gaps.items(), key=lambda x: x[1])
