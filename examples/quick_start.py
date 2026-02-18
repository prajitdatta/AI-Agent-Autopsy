"""
examples/quick_start.py

Evaluate a single agent on a single task. See results in seconds.
Zero API keys, zero external dependencies.

Run:
    python examples/quick_start.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.agent import PerfectAgent, WrongToolAgent, HallucinatorAgent
from src.runner import AgentRunner, RunnerConfig
from src.metrics import run_all_metrics
from src.evaluator import EvalSuite
from tasks.task_registry import TASKS
from tasks.tools_registry import get_tools


def main():
    print("=" * 65)
    print("  AI Agent Autopsy — Quick Start")
    print("=" * 65)

    TOOLS = get_tools()
    task  = TASKS[0]   # "Search the web and summarise the results"

    print(f"\n[Task]")
    print(f"  ID:          {task['id']}")
    print(f"  Description: {task['description']}")
    print(f"  Expected:    {task['expected_tools']}")
    print(f"  Budget:      ${task['budget_usd']}")

    runner = AgentRunner(RunnerConfig(verbose=False))

    # ── Run three agents on the same task ────────────────────
    agents = [PerfectAgent(), WrongToolAgent(), HallucinatorAgent()]

    for agent in agents:
        result  = runner.run(agent, task, TOOLS)
        metrics = run_all_metrics(result.trace, task)
        scores  = {m.name: m.score for m in metrics}
        overall = sum(scores.values()) / len(scores)

        icon = "✅" if overall >= 0.7 else "❌"
        print(f"\n[{agent.name}]  overall={overall:.3f}  {icon}")
        print(f"  Steps: {result.steps_run} | Tokens: {result.trace.total_tokens:,} | "
              f"Cost: ${result.trace.total_cost_usd:.5f} | Halted: {result.halted_by}")
        print(f"  Final answer: {result.trace.final_answer[:80]!r}")
        print(f"  Key metrics:")
        key_metrics = ["tool_selection_accuracy", "argument_correctness",
                       "answer_correctness", "step_efficiency"]
        for name in key_metrics:
            score = scores.get(name, 0.0)
            bar   = "█" * max(1, int(score * 15))
            icon2 = "✅" if score >= 0.7 else "❌"
            print(f"    {icon2} {name:<35} {score:.3f}  {bar}")

    # ── The 5-line version ────────────────────────────────────
    print(f"\n{'─'*65}")
    print("  The 5-line version:\n")
    print("    from src.agent import PerfectAgent")
    print("    from src.evaluator import EvalSuite")
    print("    from tasks.task_registry import TASKS")
    print("    from tasks.tools_registry import get_tools")
    print("    report = EvalSuite(TASKS, get_tools()).run(PerfectAgent())")
    print("    print(report.summary())")
    print(f"{'─'*65}")


if __name__ == "__main__":
    main()
