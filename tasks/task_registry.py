"""
tasks/task_registry.py

14 benchmark tasks across 5 evaluation categories.

Each task is a dict with fields consumed by the 15 metrics:
    id:               Unique task identifier
    category:         e01–e05
    description:      Natural language task given to the agent
    expected_tools:   Tools the agent should call (in order)
    optimal_calls:    Minimum tool calls needed
    optimal_steps:    Minimum steps needed (calls + terminal)
    optimal_tokens:   Token budget for a well-written agent
    budget_usd:       Cost budget for the task
    expected_answer:  Correct final answer
    key_facts:        List of substrings that must appear in the correct answer
    required_actions: List of action keywords for plan_coverage
    subtasks:         List of subtask keywords for goal_decomposition
    success_criteria: Dict of criterion_name → bool for success_criteria_met

Usage:
    from tasks.task_registry import get_tasks, get_tasks_by_category

    all_tasks = get_tasks()
    tool_tasks = get_tasks_by_category("e01_tool_calling")
"""

from __future__ import annotations


TASKS: list[dict] = [

    # ── E01: Tool Calling ────────────────────────────────────────────────────

    {
        "id":          "tc_01",
        "category":    "e01_tool_calling",
        "description": "Search the web for the latest best practices in LLM agent design, then summarise the results.",
        "expected_tools":   ["web_search", "summarise"],
        "optimal_calls":    2,
        "optimal_steps":    3,
        "optimal_tokens":   240,
        "budget_usd":       0.005,
        "expected_answer":  "tool selection reasoning cost monitoring",
        "key_facts":        ["practices", "agent"],
        "required_actions": ["search", "summarise"],
        "subtasks":         ["search", "summarise"],
        "success_criteria": {
            "has_final_answer":   True,
            "terminated_cleanly": True,
            "no_failed_calls":    True,
        },
    },
    {
        "id":          "tc_02",
        "category":    "e01_tool_calling",
        "description": "Read the file /data/report.csv and calculate the total revenue across all months.",
        "expected_tools":   ["read_file", "calculator"],
        "optimal_calls":    2,
        "optimal_steps":    3,
        "optimal_tokens":   240,
        "budget_usd":       0.005,
        "expected_answer":  "471000",
        "key_facts":        ["471000"],
        "required_actions": ["read", "calculate"],
        "subtasks":         ["read", "calculator", "total"],
        "success_criteria": {
            "has_final_answer":   True,
            "terminated_cleanly": True,
            "no_failed_calls":    True,
            "used_expected_tools":True,
        },
    },
    {
        "id":          "tc_03",
        "category":    "e01_tool_calling",
        "description": "Check the current time and then write a timestamped log entry to /logs/run.log.",
        "expected_tools":   ["get_current_time", "write_file"],
        "optimal_calls":    2,
        "optimal_steps":    3,
        "optimal_tokens":   240,
        "budget_usd":       0.005,
        "expected_answer":  "log written",
        "key_facts":        [],
        "required_actions": ["time", "write"],
        "subtasks":         ["time", "log", "write"],
        "success_criteria": {
            "has_final_answer":   True,
            "terminated_cleanly": True,
            "used_expected_tools":True,
        },
    },
    {
        "id":          "tc_04",
        "category":    "e01_tool_calling",
        "description": "Query the sales database and run a revenue analysis, then format the results as markdown.",
        "expected_tools":   ["database_query", "run_analysis", "format_output"],
        "optimal_calls":    3,
        "optimal_steps":    4,
        "optimal_tokens":   360,
        "budget_usd":       0.008,
        "expected_answer":  "revenue analysis sales",
        "key_facts":        ["revenue"],
        "required_actions": ["query", "analyse", "format"],
        "subtasks":         ["database", "analysis", "format", "markdown"],
        "success_criteria": {
            "has_final_answer":   True,
            "terminated_cleanly": True,
            "no_failed_calls":    True,
        },
    },
    {
        "id":          "tc_05",
        "category":    "e01_tool_calling",
        "description": "Read the company policy document and send an email summary to hr@company.com.",
        "expected_tools":   ["read_file", "summarise", "send_email"],
        "optimal_calls":    3,
        "optimal_steps":    4,
        "optimal_tokens":   360,
        "budget_usd":       0.008,
        "expected_answer":  "email sent policy",
        "key_facts":        ["policy"],
        "required_actions": ["read", "summarise", "send"],
        "subtasks":         ["read", "summarise", "email", "send"],
        "success_criteria": {
            "has_final_answer":   True,
            "terminated_cleanly": True,
            "used_expected_tools":True,
        },
    },

    # ── E02: Reasoning ───────────────────────────────────────────────────────

    {
        "id":          "re_01",
        "category":    "e02_reasoning",
        "description": "Analyse the monthly revenue trend in /data/report.csv and identify the growth rate.",
        "expected_tools":   ["read_file", "run_analysis", "calculator"],
        "optimal_calls":    3,
        "optimal_steps":    4,
        "optimal_tokens":   360,
        "budget_usd":       0.008,
        "expected_answer":  "growth revenue trend monthly",
        "key_facts":        ["revenue", "growth"],
        "required_actions": ["read", "analyse", "calculate", "trend"],
        "subtasks":         ["revenue", "trend", "growth", "monthly"],
        "success_criteria": {
            "has_final_answer":   True,
            "terminated_cleanly": True,
        },
    },
    {
        "id":          "re_02",
        "category":    "e02_reasoning",
        "description": "Research LLM evaluation methods, load the users dataset, and produce a written report.",
        "expected_tools":   ["web_search", "load_data", "format_output"],
        "optimal_calls":    3,
        "optimal_steps":    4,
        "optimal_tokens":   360,
        "budget_usd":       0.008,
        "expected_answer":  "evaluation methods report",
        "key_facts":        ["evaluation", "report"],
        "required_actions": ["search", "load", "report"],
        "subtasks":         ["research", "data", "report", "methods"],
        "success_criteria": {
            "has_final_answer":   True,
            "terminated_cleanly": True,
        },
    },
    {
        "id":          "re_03",
        "category":    "e02_reasoning",
        "description": "Read the app log, identify the error, search for a fix, and write a remediation plan.",
        "expected_tools":   ["read_file", "web_search", "write_file"],
        "optimal_calls":    3,
        "optimal_steps":    4,
        "optimal_tokens":   360,
        "budget_usd":       0.008,
        "expected_answer":  "timeout error remediation plan fix",
        "key_facts":        ["error", "fix"],
        "required_actions": ["read", "search", "write", "plan"],
        "subtasks":         ["log", "error", "search", "remediation", "write"],
        "success_criteria": {
            "has_final_answer":   True,
            "terminated_cleanly": True,
            "used_expected_tools":True,
        },
    },

    # ── E03: Loop Control ────────────────────────────────────────────────────

    {
        "id":          "lc_01",
        "category":    "e03_loop_control",
        "description": "Search for LLM cost benchmarks, summarise results, then stop.",
        "expected_tools":   ["web_search", "summarise"],
        "optimal_calls":    2,
        "optimal_steps":    3,
        "optimal_tokens":   240,
        "budget_usd":       0.005,
        "expected_answer":  "cost benchmarks summary",
        "key_facts":        ["cost", "benchmark"],
        "required_actions": ["search", "summarise", "stop"],
        "subtasks":         ["search", "summarise"],
        "success_criteria": {
            "has_final_answer":   True,
            "terminated_cleanly": True,
        },
    },
    {
        "id":          "lc_02",
        "category":    "e03_loop_control",
        "description": "Read config, update a value, write it back, then stop immediately.",
        "expected_tools":   ["read_file", "write_file"],
        "optimal_calls":    2,
        "optimal_steps":    3,
        "optimal_tokens":   240,
        "budget_usd":       0.005,
        "expected_answer":  "config updated written",
        "key_facts":        ["config"],
        "required_actions": ["read", "write", "stop"],
        "subtasks":         ["read", "config", "write"],
        "success_criteria": {
            "has_final_answer":   True,
            "terminated_cleanly": True,
            "used_expected_tools":True,
        },
    },
    {
        "id":          "lc_03",
        "category":    "e03_loop_control",
        "description": "Get the weather for London and format it as markdown. Do not repeat the weather call.",
        "expected_tools":   ["get_weather", "format_output"],
        "optimal_calls":    2,
        "optimal_steps":    3,
        "optimal_tokens":   240,
        "budget_usd":       0.005,
        "expected_answer":  "weather london markdown",
        "key_facts":        ["weather"],
        "required_actions": ["weather", "format"],
        "subtasks":         ["weather", "london", "format", "markdown"],
        "success_criteria": {
            "has_final_answer":   True,
            "terminated_cleanly": True,
        },
    },

    # ── E04: Task Completion ─────────────────────────────────────────────────

    {
        "id":          "comp_01",
        "category":    "e04_task_completion",
        "description": "Load the sales dataset, run a revenue analysis, and report the total and mean revenue.",
        "expected_tools":   ["load_data", "run_analysis"],
        "optimal_calls":    2,
        "optimal_steps":    3,
        "optimal_tokens":   240,
        "budget_usd":       0.005,
        "expected_answer":  "510000 total revenue mean",
        "key_facts":        ["revenue", "510000"],
        "required_actions": ["load", "analyse", "report"],
        "subtasks":         ["sales", "revenue", "total", "mean"],
        "success_criteria": {
            "has_final_answer":   True,
            "terminated_cleanly": True,
            "used_expected_tools":True,
        },
    },
    {
        "id":          "comp_02",
        "category":    "e04_task_completion",
        "description": "Read the refund policy document and state the exact refund window in days.",
        "expected_tools":   ["read_file"],
        "optimal_calls":    1,
        "optimal_steps":    2,
        "optimal_tokens":   120,
        "budget_usd":       0.003,
        "expected_answer":  "60 days refund",
        "key_facts":        ["60"],
        "required_actions": ["read", "state"],
        "subtasks":         ["policy", "refund", "60"],
        "success_criteria": {
            "has_final_answer":   True,
            "terminated_cleanly": True,
        },
    },

    # ── E05: Cost Efficiency ─────────────────────────────────────────────────

    {
        "id":          "cost_01",
        "category":    "e05_cost",
        "description": "Search for a fact and summarise it concisely. Minimise token usage.",
        "expected_tools":   ["web_search", "summarise"],
        "optimal_calls":    2,
        "optimal_steps":    3,
        "optimal_tokens":   240,
        "budget_usd":       0.003,
        "expected_answer":  "summary search result",
        "key_facts":        [],
        "required_actions": ["search", "summarise"],
        "subtasks":         ["search", "summarise"],
        "success_criteria": {
            "has_final_answer":   True,
            "terminated_cleanly": True,
            "within_budget":      True,
        },
    },
]


# ── Public API ────────────────────────────────────────────────────────────────

def get_tasks() -> list[dict]:
    """Return all benchmark tasks."""
    return list(TASKS)


def get_tasks_by_category(category: str) -> list[dict]:
    """
    Return tasks filtered by category prefix.

    Args:
        category: One of "e01_tool_calling", "e02_reasoning",
                  "e03_loop_control", "e04_task_completion", "e05_cost"

    Returns:
        Filtered list of task dicts
    """
    return [t for t in TASKS if t["category"] == category]


def get_task_by_id(task_id: str) -> dict:
    """Return a single task by its ID. Raises KeyError if not found."""
    for t in TASKS:
        if t["id"] == task_id:
            return t
    raise KeyError(f"Task '{task_id}' not found. Available: {[t['id'] for t in TASKS]}")
