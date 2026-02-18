"""
examples/custom_task.py

Define your own evaluation task and run it against all built-in agents.
Shows the full task schema and how to add domain-specific evals.

Run:
    python examples/custom_task.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.agent import PerfectAgent, WrongToolAgent, HallucinatorAgent, ChattyAgent
from src.evaluator import EvalSuite
from src.runner import AgentRunner, RunnerConfig
from src.metrics import run_all_metrics
from tasks.tools_registry import get_tools, reset_state


# ── Define a custom task ──────────────────────────────────────────────────────
# Full schema documented here. Every field is optional except id, description.

CUSTOM_TASKS = [
    {
        "id":          "custom_01",
        "category":    "custom",
        "description": "Look up the current weather and write a formatted travel advisory.",
        "expected_tools":  ["get_weather", "format_output"],
        "required_actions":["get_weather", "format"],
        "subtasks":        ["weather", "travel", "advisory", "format"],
        "optimal_steps":   3,          # expected_tools + 1 terminal step
        "optimal_calls":   2,
        "optimal_tokens":  240,        # 2 steps × 120 tokens/step
        "budget_usd":      0.005,
        "expected_answer": "Travel advisory based on current conditions",
        "key_facts":       ["weather", "advisory"],
        "success_criteria": {
            "has_final_answer":   True,
            "terminated_cleanly": True,
            "no_failed_calls":    True,
            "used_expected_tools":True,
            "within_budget":      True,
        },
    },
    {
        "id":          "custom_02",
        "category":    "custom",
        "description": "Load a dataset, run a statistical analysis, and export a report.",
        "expected_tools":  ["load_data", "run_analysis", "format_output"],
        "required_actions":["load", "analyse", "report"],
        "subtasks":        ["data", "statistics", "analysis", "export"],
        "optimal_steps":   4,
        "optimal_calls":   3,
        "optimal_tokens":  360,
        "budget_usd":      0.01,
        "expected_answer": "Statistical analysis complete with findings",
        "key_facts":       ["analysis", "findings"],
        "success_criteria": {
            "has_final_answer":   True,
            "terminated_cleanly": True,
            "no_failed_calls":    True,
            "used_expected_tools":True,
            "within_budget":      True,
        },
    },
    {
        "id":          "custom_03",
        "category":    "custom",
        "description": "Read a file, summarise it, and send the summary by email.",
        "expected_tools":  ["read_file", "summarise", "send_email"],
        "required_actions":["read", "summarise", "send", "email"],
        "subtasks":        ["file", "summary", "email", "send"],
        "optimal_steps":   4,
        "optimal_calls":   3,
        "optimal_tokens":  360,
        "budget_usd":      0.008,
        "expected_answer": "File summarised and emailed successfully",
        "key_facts":       ["summary", "email"],
        "success_criteria": {
            "has_final_answer":   True,
            "terminated_cleanly": True,
            "no_failed_calls":    True,
        },
    },
]


def main():
    print("=" * 65)
    print("  AI Agent Autopsy — Custom Autopsies")
    print("=" * 65)

    TOOLS = get_tools()

    # Show task schema
    print(f"\n[Custom task schema]")
    print(f"  {len(CUSTOM_TASKS)} tasks defined")
    for t in CUSTOM_TASKS:
        print(f"  {t['id']:12} tools={t['expected_tools']} budget=${t['budget_usd']}")

    # ── Run the suite on custom tasks ─────────────────────────
    agents = [PerfectAgent(), WrongToolAgent(), HallucinatorAgent(), ChattyAgent()]
    suite  = EvalSuite(CUSTOM_TASKS, TOOLS, pass_threshold=0.7)

    print(f"\n[Results on custom tasks — {len(agents)} agents × {len(CUSTOM_TASKS)} tasks × 15 metrics]")
    print(f"\n  {'Agent':<25} {'Score':>7} {'Pass Rate':>10} {'Tokens':>8} {'Cost':>10}")
    print(f"  {'─'*64}")

    for agent in agents:
        reset_state()
        report = suite.run(agent)
        print(
            f"  {agent.name:<25} {report.mean_score:>7.3f} "
            f"{report.pass_rate:>9.1%} {report.total_tokens:>8,} "
            f"${report.total_cost:>9.5f}"
        )

    # ── Detailed report for PerfectAgent ──────────────────────
    print(f"\n[Detailed metrics for PerfectAgent on custom tasks]")
    reset_state()
    report = suite.run(PerfectAgent())
    print(report.summary())

    # ── Add custom tasks to the built-in registry ─────────────
    print(f"\n[Mixing custom + built-in tasks]")
    from tasks.task_registry import TASKS as BUILTIN_TASKS
    combined_tasks = BUILTIN_TASKS + CUSTOM_TASKS
    reset_state()
    mixed_suite  = EvalSuite(combined_tasks, TOOLS)
    mixed_report = mixed_suite.run(PerfectAgent())
    print(f"  PerfectAgent on {len(combined_tasks)} tasks: "
          f"score={mixed_report.mean_score:.3f} pass={mixed_report.pass_rate:.0%}")

    print(f"\n[Tip] Add your own tasks to tasks/task_registry.py")
    print(f"  or pass a custom list to EvalSuite(tasks=my_tasks, tools=TOOLS)")


if __name__ == "__main__":
    main()
