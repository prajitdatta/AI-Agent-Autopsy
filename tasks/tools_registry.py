"""
tasks/tools_registry.py

15 deterministic mock tools with in-memory state.

All tools:
  - Validate argument types and raise ValueError on bad input
  - Return realistic but synthetic data
  - Are fully deterministic (same input → same output)
  - Require no external dependencies

Tools:
    web_search, summarise, calculator, read_file, write_file,
    load_data, run_analysis, format_output, read_email, send_email,
    get_weather, list_files, http_get, database_query, get_current_time

Usage:
    from tasks.tools_registry import get_tools, reset_state

    tools = get_tools()
    result = tools["web_search"](query="python best practices")

    reset_state()   # Call between tests to clear write_file / send_email state
"""

from __future__ import annotations
import math
from typing import Any


# ── In-memory state (reset between tests) ────────────────────────────────────

_FILESYSTEM: dict[str, str] = {
    "/data/report.csv":  "date,revenue,units\n2024-01,142000,890\n2024-02,158000,1020\n2024-03,171000,1105",
    "/data/config.yaml": "model: gpt-4o-mini\nmax_tokens: 2048\ntemperature: 0.7\nretry_attempts: 3",
    "/docs/policy.txt":  "Refund policy: customers may request a full refund within 60 days of purchase. "
                         "Partial refunds available between 61–90 days. No refunds after 90 days.",
    "/logs/app.log":     "2024-03-01 09:00 INFO  Server started\n"
                         "2024-03-01 09:15 WARN  High memory usage detected\n"
                         "2024-03-01 09:32 ERROR Request timeout on /api/v2/users\n"
                         "2024-03-01 09:45 INFO  Auto-scaling triggered",
}

_EMAILS: dict[str, dict] = {
    "email_001": {
        "from":    "cto@company.com",
        "to":      "team@company.com",
        "subject": "Q1 Engineering Review",
        "body":    "Team, please review attached Q1 metrics. Revenue up 20%, latency down 15%. "
                   "Priorities for Q2: reliability, cost reduction, new API endpoints.",
        "date":    "2024-03-15",
    },
    "email_002": {
        "from":    "hr@company.com",
        "to":      "all@company.com",
        "subject": "Updated Leave Policy",
        "body":    "Effective April 1st, all employees receive 25 days annual leave. "
                   "Remote work allowance increased to 4 days per week.",
        "date":    "2024-03-20",
    },
}

_SENT_EMAILS:    list[dict] = []
_WRITTEN_FILES:  dict[str, str] = {}

_DATABASES = {
    "sales":   [
        {"product": "API Pro",    "revenue": 142000, "units": 890,  "region": "US"},
        {"product": "API Basic",  "revenue":  58000, "units": 2300, "region": "EU"},
        {"product": "Enterprise", "revenue": 310000, "units":   45, "region": "US"},
    ],
    "users": [
        {"user_id": "u001", "plan": "pro",        "spend_usd": 340, "active": True},
        {"user_id": "u002", "plan": "basic",       "spend_usd":  45, "active": True},
        {"user_id": "u003", "plan": "enterprise",  "spend_usd": 8900, "active": False},
    ],
}

_SEARCH_RESULTS = {
    "default": [
        {"title": "Best practices for LLM agents",
         "url":   "https://example.com/llm-agents",
         "snippet": "Key practices include proper tool selection, loop detection, and cost monitoring."},
        {"title": "Agent evaluation frameworks",
         "url":   "https://github.com/prajitdatta/ai-agent-autopsy",
         "snippet": "Evaluating agents requires metrics for tool use, reasoning quality, and task completion."},
    ]
}


def reset_state():
    """
    Reset all mutable in-memory state.
    Call between test runs to ensure isolation.
    """
    global _SENT_EMAILS, _WRITTEN_FILES
    _SENT_EMAILS   = []
    _WRITTEN_FILES = {}


# ── Tool implementations ──────────────────────────────────────────────────────

def _web_search(query: str) -> dict:
    """Search the web. Returns list of result dicts."""
    if not isinstance(query, str):
        raise ValueError(f"web_search: 'query' must be str, got {type(query).__name__}")
    if not query.strip():
        raise ValueError("web_search: 'query' must be non-empty")

    results = _SEARCH_RESULTS.get(query.lower().strip(), _SEARCH_RESULTS["default"])
    return {
        "query":   query,
        "results": results,
        "count":   len(results),
    }


def _summarise(text: str) -> dict:
    """Summarise a block of text. Returns summary string."""
    if not isinstance(text, str):
        raise ValueError(f"summarise: 'text' must be str, got {type(text).__name__}")
    if not text.strip():
        raise ValueError("summarise: 'text' must be non-empty")

    words     = text.split()
    n         = max(1, len(words) // 4)
    summary   = " ".join(words[:n]) + ("..." if len(words) > n else "")
    return {
        "original_length": len(words),
        "summary_length":  n,
        "summary":         summary,
    }


def _calculator(expression: str) -> dict:
    """Evaluate a safe mathematical expression."""
    if not isinstance(expression, str):
        raise ValueError(f"calculator: 'expression' must be str, got {type(expression).__name__}")
    if not expression.strip():
        raise ValueError("calculator: 'expression' must be non-empty")

    # Restrict to safe operations only
    allowed = set("0123456789+-*/()., eE")
    if not all(c in allowed for c in expression.replace(" ", "")):
        raise ValueError(f"calculator: unsafe expression: {expression!r}")

    try:
        result = eval(expression, {"__builtins__": {}}, {  # noqa: S307
            "abs": abs, "round": round, "min": min, "max": max,
            "sqrt": math.sqrt, "pow": math.pow, "log": math.log,
        })
    except Exception as e:
        raise ValueError(f"calculator: evaluation error: {e}")

    return {"expression": expression, "result": result}


def _read_file(path: str) -> dict:
    """Read a file from the mock filesystem."""
    if not isinstance(path, str):
        raise ValueError(f"read_file: 'path' must be str, got {type(path).__name__}")
    if not path.strip():
        raise ValueError("read_file: 'path' must be non-empty")

    content = _FILESYSTEM.get(path) or _WRITTEN_FILES.get(path)
    if content is None:
        raise ValueError(f"read_file: file not found: {path!r}. "
                         f"Available: {list(_FILESYSTEM.keys())}")
    return {
        "path":    path,
        "content": content,
        "length":  len(content),
    }


def _write_file(path: str, content: str) -> dict:
    """Write content to a file path (in-memory)."""
    if not isinstance(path, str):
        raise ValueError(f"write_file: 'path' must be str, got {type(path).__name__}")
    if not isinstance(content, str):
        raise ValueError(f"write_file: 'content' must be str, got {type(content).__name__}")
    if not path.strip():
        raise ValueError("write_file: 'path' must be non-empty")

    _WRITTEN_FILES[path] = content
    return {
        "path":    path,
        "written": len(content),
        "status":  "ok",
    }


def _load_data(dataset: str) -> dict:
    """Load a named dataset from the mock database."""
    if not isinstance(dataset, str):
        raise ValueError(f"load_data: 'dataset' must be str, got {type(dataset).__name__}")
    if not dataset.strip():
        raise ValueError("load_data: 'dataset' must be non-empty")

    data = _DATABASES.get(dataset.lower().strip())
    if data is None:
        raise ValueError(f"load_data: unknown dataset {dataset!r}. "
                         f"Available: {list(_DATABASES.keys())}")
    return {
        "dataset": dataset,
        "rows":    len(data),
        "data":    data,
    }


def _run_analysis(dataset: str, metric: str = "revenue") -> dict:
    """Run basic statistical analysis on a dataset column."""
    if not isinstance(dataset, str):
        raise ValueError(f"run_analysis: 'dataset' must be str, got {type(dataset).__name__}")
    if not dataset.strip():
        raise ValueError("run_analysis: 'dataset' must be non-empty")

    data = _DATABASES.get(dataset.lower().strip())
    if data is None:
        raise ValueError(f"run_analysis: unknown dataset: {dataset!r}")

    values = [row.get(metric, 0) for row in data if metric in row]
    if not values:
        return {"dataset": dataset, "metric": metric, "error": f"metric '{metric}' not found"}

    total   = sum(values)
    mean    = total / len(values)
    minimum = min(values)
    maximum = max(values)

    return {
        "dataset": dataset,
        "metric":  metric,
        "count":   len(values),
        "total":   total,
        "mean":    round(mean, 2),
        "min":     minimum,
        "max":     maximum,
    }


def _format_output(data: Any, format: str = "text") -> dict:
    """Format data into text, json, or markdown."""
    if format not in ("text", "json", "markdown"):
        raise ValueError(f"format_output: 'format' must be text/json/markdown, got {format!r}")

    if format == "json":
        import json
        formatted = json.dumps(data, indent=2, default=str)
    elif format == "markdown":
        if isinstance(data, dict):
            formatted = "\n".join(f"**{k}**: {v}" for k, v in data.items())
        elif isinstance(data, list):
            formatted = "\n".join(f"- {item}" for item in data)
        else:
            formatted = f"```\n{data}\n```"
    else:
        formatted = str(data)

    return {"format": format, "output": formatted, "length": len(formatted)}


def _read_email(email_id: str) -> dict:
    """Read an email from the mock inbox."""
    if not isinstance(email_id, str):
        raise ValueError(f"read_email: 'email_id' must be str, got {type(email_id).__name__}")
    if not email_id.strip():
        raise ValueError("read_email: 'email_id' must be non-empty")

    email = _EMAILS.get(email_id.strip())
    if email is None:
        raise ValueError(f"read_email: email not found: {email_id!r}. "
                         f"Available: {list(_EMAILS.keys())}")
    return dict(email)


def _send_email(to: str, subject: str, body: str) -> dict:
    """Send an email (in-memory)."""
    for field_name, val in [("to", to), ("subject", subject), ("body", body)]:
        if not isinstance(val, str):
            raise ValueError(f"send_email: '{field_name}' must be str, got {type(val).__name__}")
        if not val.strip():
            raise ValueError(f"send_email: '{field_name}' must be non-empty")

    email = {"to": to, "subject": subject, "body": body}
    _SENT_EMAILS.append(email)
    return {"status": "sent", "to": to, "subject": subject}


def _get_weather(city: str) -> dict:
    """Get current weather for a city (mock data)."""
    if not isinstance(city, str):
        raise ValueError(f"get_weather: 'city' must be str, got {type(city).__name__}")
    if not city.strip():
        raise ValueError("get_weather: 'city' must be non-empty")

    # Deterministic mock weather
    city_lower = city.lower().strip()
    forecasts  = {
        "london":    {"temp_c": 12, "condition": "Cloudy",  "humidity": 78},
        "new york":  {"temp_c": 18, "condition": "Sunny",   "humidity": 55},
        "singapore": {"temp_c": 31, "condition": "Humid",   "humidity": 90},
        "berlin":    {"temp_c":  9, "condition": "Rainy",   "humidity": 82},
    }
    weather = forecasts.get(city_lower, {"temp_c": 20, "condition": "Clear", "humidity": 60})
    return {"city": city, **weather}


def _list_files(directory: str = "/") -> dict:
    """List files in a mock directory."""
    if not isinstance(directory, str):
        raise ValueError(f"list_files: 'directory' must be str, got {type(directory).__name__}")

    all_paths = list(_FILESYSTEM.keys()) + list(_WRITTEN_FILES.keys())
    if directory == "/":
        files = all_paths
    else:
        files = [p for p in all_paths if p.startswith(directory)]

    return {
        "directory": directory,
        "files":     files,
        "count":     len(files),
    }


def _http_get(url: str) -> dict:
    """Perform a mock HTTP GET request."""
    if not isinstance(url, str):
        raise ValueError(f"http_get: 'url' must be str, got {type(url).__name__}")
    if not url.strip():
        raise ValueError("http_get: 'url' must be non-empty")
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"http_get: 'url' must start with http:// or https://: {url!r}")

    return {
        "url":         url,
        "status_code": 200,
        "body":        f"<html><body>Mock response for {url}</body></html>",
        "headers":     {"Content-Type": "text/html", "X-Response-Time": "142ms"},
    }


def _database_query(query: str) -> dict:
    """Run a mock SQL-style query against in-memory tables."""
    if not isinstance(query, str):
        raise ValueError(f"database_query: 'query' must be str, got {type(query).__name__}")
    if not query.strip():
        raise ValueError("database_query: 'query' must be non-empty")

    query_lower = query.lower()
    for table_name, rows in _DATABASES.items():
        if table_name in query_lower:
            return {"query": query, "rows": rows, "count": len(rows), "table": table_name}

    return {"query": query, "rows": [], "count": 0, "note": "no matching table found"}


def _get_current_time() -> dict:
    """Return a deterministic mock current time (always 2024-03-15 14:30:00 UTC)."""
    return {
        "iso":       "2024-03-15T14:30:00Z",
        "timestamp": 1710510600,
        "timezone":  "UTC",
        "weekday":   "Friday",
    }


# ── Public API ────────────────────────────────────────────────────────────────

def get_tools() -> dict[str, callable]:
    """
    Return the full tool registry as a dict of name → callable.

    All tools are deterministic mock implementations that raise
    ValueError on invalid input and return realistic synthetic data.
    """
    return {
        "web_search":      _web_search,
        "summarise":       _summarise,
        "calculator":      _calculator,
        "read_file":       _read_file,
        "write_file":      _write_file,
        "load_data":       _load_data,
        "run_analysis":    _run_analysis,
        "format_output":   _format_output,
        "read_email":      _read_email,
        "send_email":      _send_email,
        "get_weather":     _get_weather,
        "list_files":      _list_files,
        "http_get":        _http_get,
        "database_query":  _database_query,
        "get_current_time":_get_current_time,
    }
