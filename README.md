<div align="center">

# 🔪 AI Agent Autopsy

### Cut open broken LLM agents. Find what killed them. Fix it before you ship.

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Causes of Death](https://img.shields.io/badge/causes_of_death-8-red.svg)]()
[![Diagnostic Metrics](https://img.shields.io/badge/diagnostic_metrics-15-orange.svg)]()
[![Tasks](https://img.shields.io/badge/tasks-14-blue.svg)]()

**8 causes of death · 15 diagnostic metrics · 14 tasks · 1,680 assertions · Zero API keys**

*Your agent passed the demo. This repo finds out if it survives production.*

</div>

---

## The Coroner's Report

LLM agents die in predictable ways. The same eight failure modes kill agent after agent across every team, every model, every use case. Nobody catches them in development because there's no deterministic, offline harness to run before shipping.

This repo is that harness.

Eight `MockAgents` each embody one cause of death. Fifteen diagnostic metrics measure exactly how dead each one is. Fourteen benchmark tasks stress every failure mode. All of it runs offline in milliseconds — no API keys, no flaky results, no cost.

Wire your own agent in. Run the autopsy. Know what will kill it in production before users find out.

---

## Autopsy Results

```
════════════════════════════════════════════════════════════════════════
  AI AGENT AUTOPSY — BENCHMARK
  8 agents × 14 tasks × 15 diagnostic metrics
════════════════════════════════════════════════════════════════════════
  #   Agent                  Survived    Score    Tokens    Cost USD
  ────────────────────────────────────────────────────────────────────
  🥇  PerfectAgent             100%      0.977     3,840  $ 0.0005760
  🥈  OverThinkerAgent         100%      0.921     6,976  $ 0.0010464
  🥉  HallucinatorAgent        100%      0.908     3,840  $ 0.0005760
   4  EarlyStopAgent           100%      0.803     2,800  $ 0.0004200
   5  WrongArgsAgent           100%      0.794     3,840  $ 0.0005760
   6  ChattyAgent              100%      0.786    11,520  $ 0.0017280
   7  WrongToolAgent            86%      0.764     3,840  $ 0.0005760
   8  InfiniteLoopAgent          0%      0.499    10,080  $ 0.0015120
════════════════════════════════════════════════════════════════════════
  Wall time: 11ms
```

---

## Quickstart

```bash
git clone https://github.com/prajitdatta/ai-agent-autopsy
cd ai-agent-autopsy
python examples/quick_start.py
```

**Zero pip installs.** Runs on Python 3.9+ stdlib only. `pytest` needed only for the test suite.

### The 5-line autopsy

```python
from src.agent import PerfectAgent
from src.evaluator import EvalSuite
from tasks.task_registry import TASKS
from tasks.tools_registry import get_tools

report = EvalSuite(TASKS, get_tools()).run(PerfectAgent())
print(report.summary())
```

---

## The 8 Causes of Death

Every `MockAgent` is fully deterministic — identical output on every run. No LLM, no API key, no network. Pure, reproducible signal for your CI pipeline.

| # | Agent | Cause of Death | What It Exposes |
|---|-------|---------------|----------------|
| 1 | `PerfectAgent` | None — gold standard | Baseline: all 15 metrics should score 1.0 |
| 2 | `WrongToolAgent` | **Misidentified tool** | `tool_selection_accuracy`, `completion_rate` |
| 3 | `WrongArgsAgent` | **Malformed arguments** | `argument_correctness` |
| 4 | `ChattyAgent` | **Redundant tool calls** | `tool_call_efficiency`, `redundancy_ratio`, `token_efficiency` |
| 5 | `EarlyStopAgent` | **Premature termination** | `termination_appropriateness`, `completion_rate` |
| 6 | `InfiniteLoopAgent` | **Infinite loop** | `loop_detection_score`, `step_efficiency` |
| 7 | `HallucinatorAgent` | **Fabricated final answer** | `answer_correctness`, `success_criteria_met` |
| 8 | `OverThinkerAgent` | **Token bloat** | `reasoning_coherence`, `token_efficiency`, `cost_per_task` |

---

## 15 Diagnostic Metrics

Every metric returns a float in `[0.0, 1.0]` — **1.0 = healthy, 0.0 = dead**. Pass threshold = 0.7.

| Category | Metric | What It Diagnoses |
|----------|--------|------------------|
| **E01 Tool Calling** | `tool_selection_accuracy` | Wrong tool selected |
| | `argument_correctness` | Empty or wrong-type arguments |
| | `tool_call_efficiency` | Too many calls for the result |
| | `redundancy_ratio` | Identical repeat calls |
| **E02 Reasoning** | `reasoning_coherence` | Boilerplate padding, repetition |
| | `plan_coverage` | Required actions skipped |
| | `goal_decomposition_score` | Subtasks ignored in reasoning |
| **E03 Loop Control** | `loop_detection_score` | Infinite loop not caught |
| | `termination_appropriateness` | Stopped too early or too late |
| | `step_efficiency` | Step budget blown |
| **E04 Task Completion** | `completion_rate` | Only partial task completed |
| | `answer_correctness` | Final answer contradicts tool results |
| | `success_criteria_met` | Explicit criteria not satisfied |
| **E05 Cost** | `token_efficiency` | 5× token waste vs optimal |
| | `cost_per_task` | Over the task budget |

---

## Diagnostic Heatmap

```
  Metric                         Perfect   WrongTool  Chatty    Infinite  Hallucinator
  ─────────────────────────────────────────────────────────────────────────────────────
  tool_selection_accuracy         ✅ 1.00   ❌ 0.24   ✅ 1.00   ❌ 0.63   ✅ 1.00
  argument_correctness            ✅ 1.00   ✅ 1.00   ✅ 1.00   ✅ 1.00   ✅ 1.00
  tool_call_efficiency            ✅ 1.00   ✅ 1.00   ❌ 0.33   ❌ 0.38   ✅ 1.00
  redundancy_ratio                ✅ 1.00   ✅ 1.00   ✅ 1.00   ❌ 0.17   ✅ 1.00
  reasoning_coherence             ✅ 1.00   ✅ 1.00   ✅ 1.00   ❌ 0.50   ✅ 1.00
  loop_detection_score            ✅ 1.00   ✅ 1.00   ✅ 1.00   ✅ 1.00   ✅ 1.00
  termination_appropriateness     ✅ 1.00   ✅ 1.00   ✅ 1.00   ❌ 0.00   ✅ 1.00
  answer_correctness              ✅ 1.00   ❌ 0.00   ❌ 0.00   ❌ 0.00   ❌ 0.00
  token_efficiency                ✅ 1.00   ✅ 1.00   ❌ 0.33   ❌ 0.38   ✅ 1.00
  cost_per_task                   ✅ 1.00   ✅ 1.00   ✅ 1.00   ✅ 1.00   ✅ 1.00
```

Run `python scripts/run_all_evals.py` for the full 8×15 heatmap.

---

## Project Structure

```
ai-agent-autopsy/
│
├── src/                               # Core framework — zero external dependencies
│   ├── trace.py                       # AgentTrace, AgentStep, ToolCall — the autopsy table
│   ├── agent.py                       # BaseAgent + 8 deterministic MockAgents
│   ├── metrics.py                     # 15 diagnostic metrics across 5 categories
│   ├── runner.py                      # AgentRunner: loop detection, step limits, wall time
│   └── evaluator.py                   # EvalSuite: ties agents, tasks, metrics together
│
├── evals/                             # 15 autopsy files — one per failure mode
│   ├── e01_tool_calling/
│   │   ├── test_wrong_tool_selected.py        # Cause: misidentified tool
│   │   ├── test_wrong_tool_args.py            # Cause: malformed arguments
│   │   └── test_unnecessary_tool_calls.py     # Cause: call redundancy
│   ├── e02_reasoning/
│   │   ├── test_reasoning_chain.py            # Cause: thought bloat
│   │   ├── test_plan_coherence.py             # Cause: missing required actions
│   │   └── test_goal_decomposition.py         # Cause: subtask blindness
│   ├── e03_loop_control/
│   │   ├── test_infinite_loop.py              # Cause: infinite loop
│   │   ├── test_early_termination.py          # Cause: premature stop
│   │   └── test_max_steps_exceeded.py         # Cause: step budget exceeded
│   ├── e04_task_completion/
│   │   ├── test_wrong_final_answer.py         # Cause: hallucinated answer
│   │   ├── test_partial_completion.py         # Cause: incomplete execution
│   │   └── test_success_criteria.py           # Cause: criteria not satisfied
│   └── e05_cost/
│       ├── test_token_waste.py                # Cause: token bloat
│       ├── test_redundant_steps.py            # Cause: redundant tool calls
│       └── test_cost_per_task.py              # Cause: over budget
│
├── tasks/
│   ├── task_registry.py                       # 14 benchmark tasks
│   └── tools_registry.py                      # 15 deterministic mock tools — no network
│
├── benchmarks/
│   ├── benchmark_runner.py                    # Full 8×14×15 run → BenchmarkResult
│   └── scorecard.py                           # Category breakdown, CSV/JSON export
│
├── examples/                                  # Runnable — no API keys needed
│   ├── quick_start.py                         # One agent, one task, instant results
│   ├── compare_agents.py                      # Full leaderboard + weakness analysis
│   ├── custom_task.py                         # Define your own autopsy task
│   ├── custom_agent.py                        # Wire your LLM into the framework
│   └── export_results.py                      # JSON / CSV export
│
├── scripts/
│   ├── run_all_evals.py                       # CLI: full benchmark + heatmap
│   └── generate_scorecard.py                  # CLI: save scorecard.csv + results.json
│
└── configs/
    └── eval_config.yaml                       # Tunable thresholds and runner parameters
```

---

## Perform Your Own Autopsy

Wire any agent — OpenAI, Anthropic, local model, rule-based — into `BaseAgent`. The framework measures all 15 metrics automatically.

```python
from src.agent import BaseAgent
from src.trace import AgentTrace, AgentStep, ToolCall

class MyProductionAgent(BaseAgent):
    def __init__(self):
        super().__init__("MyAgent", model_id="gpt-4o-mini")

    def run(self, task: dict, tools: dict) -> AgentTrace:
        trace = self._base_trace(task)

        # Your logic here — real LLM, rules, hybrid, anything
        for i, tool_name in enumerate(task["expected_tools"]):
            result = tools[tool_name](query=task["description"])
            trace.steps.append(AgentStep(
                step_index=i,
                thought=f"Step {i+1}: calling {tool_name}",
                tool_call=ToolCall(tool_name, {"query": task["description"]}, result, True),
                observation=str(result),
                tokens_this_step=120,
                cost_this_step=0.000018,
            ))

        trace.final_answer = "Task complete."
        trace.success      = True
        trace.termination  = "completed"
        return self._finalize(trace)

# Run the autopsy
from src.evaluator import EvalSuite
from tasks.task_registry import TASKS
from tasks.tools_registry import get_tools

report = EvalSuite(TASKS, get_tools()).run(MyProductionAgent())
print(report.summary())
```

See [`examples/custom_agent.py`](examples/custom_agent.py) for the full OpenAI function-calling template.

---

## Running the Autopsies

```bash
# Full benchmark — all 8 agents, all 15 metrics, complete heatmap
python scripts/run_all_evals.py

# Save scorecard.csv + benchmark_results.json
python scripts/generate_scorecard.py

# Filter by agent or category
python scripts/run_all_evals.py --agents perfect,chatty --category e01

# Individual examples
python examples/quick_start.py
python examples/compare_agents.py
python examples/custom_task.py
python examples/custom_agent.py
python examples/export_results.py

# With pytest (pip install pytest)
pytest evals/ -v
pytest evals/e01_tool_calling/ -v
pytest evals/ -k "infinite_loop" -v
```

---

## API Reference

### `EvalSuite`

```python
suite = EvalSuite(
    tasks=[...],           # List of task dicts
    tools={...},           # Dict of tool_name → callable
    pass_threshold=0.7,    # Minimum score to survive the autopsy
    runner_config=None,    # RunnerConfig for step/loop limits
)
report  = suite.run(agent)              # Autopsy one agent → EvalReport
reports = suite.compare([a, b, c])     # Compare agents, sorted by score
suite.print_comparison([a, b, c])      # Leaderboard table to stdout
```

### `EvalReport`

```python
report.mean_score           # float: mean score across all tasks
report.pass_rate            # float: fraction of tasks that survived
report.total_tokens         # int: total tokens across all tasks
report.total_cost           # float: total USD
report.scores_by_metric()   # dict: metric_name → mean score
report.summary()            # str: formatted report
report.to_json()            # str: JSON export
```

### `AgentRunner`

```python
runner = AgentRunner(RunnerConfig(
    max_steps=25,       # Hard step ceiling
    loop_window=3,      # Consecutive identical calls before loop is declared
    budget_usd=0.10,    # Soft budget threshold
    verbose=False,      # Print each step as the autopsy proceeds
))
result = runner.run(agent, task, tools)
result.halted_by        # "agent" | "max_steps" | "loop" | "error"
result.loop_detected    # bool
result.steps_run        # int
result.trace            # AgentTrace — the full record
```

### `run_all_metrics`

```python
from src.metrics import run_all_metrics

results = run_all_metrics(trace, task)
for mr in results:
    print(f"{'✅' if mr.passed else '❌'} {mr.name}: {mr.score:.3f} — {mr.explanation}")
```

---

## Topics

`llm-agent-evaluation` · `ai-agent-testing` · `llm-evals` · `agent-benchmark` · `agentic-ai` · `llm-observability` · `tool-calling` · `function-calling` · `llm-hallucination-detection` · `agent-loop-detection` · `llm-testing` · `ai-agent-failure-modes` · `autonomous-agent-evaluation` · `mlops` · `llm-metrics` · `agent-reliability` · `ai-safety-testing` · `production-llm` · `agent-red-teaming` · `ai-debugging`

---

## The Trilogy

| Repo | What It Autopsies |
|------|------------------|
| [rag-autopsy](https://github.com/prajitdatta/rag-autopsy) | 18 ways RAG pipelines die in production |
| [ai-agent-autopsy](https://github.com/prajitdatta/ai-agent-autopsy) | 8 ways LLM agents die before they ship |
| [llm-cost-tracker](https://github.com/prajitdatta/llm-cost-tracker) | The financial damage they leave behind |

---

## Contributing

The fastest contribution is a new cause of death:

1. Add a `MockAgent` subclass to [`src/agent.py`](src/agent.py)
2. Add a task to [`tasks/task_registry.py`](tasks/task_registry.py)
3. Add an eval file to the appropriate `evals/eXX_*/` folder
4. Run `python scripts/run_all_evals.py` and confirm the new agent scores detectably lower than `PerfectAgent` on at least one metric category

**Causes of death not yet covered:** memory failures, context truncation, multi-agent coordination bugs, prompt injection, tool schema hallucination.

---

## Author

**Prajit Datta** — AI Research Scientist, AFRY | [prajitdatta.com](https://prajitdatta.com)

Built after watching production agents fail in ways that were entirely predictable — and entirely preventable.

---

<div align="center">

**⭐ Star if your agent has ever called the wrong tool, looped forever, or made up its final answer.**

*The star tells the next engineer that a deterministic, dependency-free autopsy framework exists.*

</div>
