"""
examples/custom_agent.py

Shows how to wire your own LLM (real or mock) into the BaseAgent interface.

Three patterns demonstrated:
    1. RuleBasedAgent     — deterministic logic (no LLM, production-safe)
    2. SimulatedLLMAgent  — simulates what an LLM would return
    3. OpenAIAgent stub   — template for a real OpenAI function-calling agent

For a real OpenAI integration, uncomment the OpenAIAgent class and
set OPENAI_API_KEY in your environment.

Run:
    python examples/custom_agent.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.agent import BaseAgent
from src.trace import AgentTrace, AgentStep, ToolCall
from src.evaluator import EvalSuite
from tasks.task_registry import TASKS
from tasks.tools_registry import get_tools, reset_state


# ── Pattern 1: Rule-based agent (zero ML, fully deterministic) ────────────────

class RuleBasedAgent(BaseAgent):
    """
    Picks tools using simple keyword rules on the task description.
    No randomness, no LLM, completely reproducible.
    Useful as a cheap baseline before spending on LLM calls.
    """

    _KEYWORD_TOOL_MAP = {
        "search":    "web_search",
        "weather":   "get_weather",
        "email":     "send_email",
        "file":      "read_file",
        "data":      "load_data",
        "analysis":  "run_analysis",
        "calculate": "calculator",
        "time":      "get_current_time",
        "summar":    "summarise",
        "format":    "format_output",
        "write":     "write_file",
        "database":  "database_query",
    }

    def __init__(self):
        super().__init__("RuleBasedAgent")

    def run(self, task: dict, tools: dict) -> AgentTrace:
        trace = self._base_trace(task)
        desc  = task["description"].lower()

        # Pick tools based on keyword presence, in order of match
        selected_tools = []
        for keyword, tool_name in self._KEYWORD_TOOL_MAP.items():
            if keyword in desc and tool_name not in selected_tools:
                selected_tools.append(tool_name)
        if not selected_tools:
            selected_tools = ["web_search"]

        for i, tool_name in enumerate(selected_tools):
            fn   = tools.get(tool_name)
            args = {"query": task["description"]}
            try:
                result  = fn(**args) if fn else f"rule_result_{i}"
                success = True
                error   = None
            except Exception as e:
                result  = None
                success = False
                error   = str(e)

            step = AgentStep(
                step_index=i,
                thought=f"Rule match: '{keyword}' → {tool_name}",
                tool_call=ToolCall(tool_name, args, result, success, error),
                observation=str(result)[:100],
                tokens_this_step=100,
                cost_this_step=100 * 0.00000015,
            )
            trace.steps.append(step)

        trace.final_answer = f"Rule-based result for: {task['description'][:50]}"
        trace.success      = True
        trace.termination  = "completed"
        return self._finalize(trace)


# ── Pattern 2: SimulatedLLMAgent (mimics real LLM tool-calling behaviour) ────

class SimulatedLLMAgent(BaseAgent):
    """
    Simulates a chain-of-thought LLM that uses tool calling.

    In production, replace the _think() and _select_tool() methods
    with real OpenAI / Anthropic API calls.
    """

    def __init__(self, model_id: str = "gpt-4o-mini"):
        super().__init__("SimulatedLLMAgent", model_id=model_id)

    def run(self, task: dict, tools: dict) -> AgentTrace:
        trace    = self._base_trace(task)
        expected = task.get("expected_tools", ["web_search"])
        max_steps = len(expected) + 1

        for i in range(max_steps):
            # Simulate: LLM thinks, then either calls a tool or stops
            thought = self._think(task, trace, i)

            if i >= len(expected):
                # Terminal step — no more tools needed
                terminal = AgentStep(
                    step_index=i,
                    thought=thought,
                    tool_call=None,
                    observation="Task complete.",
                    tokens_this_step=60,
                    cost_this_step=60 * 0.00000015,
                )
                trace.steps.append(terminal)
                break

            tool_name = self._select_tool(task, i, expected)
            fn        = tools.get(tool_name)
            args      = self._build_args(task, tool_name)

            try:
                result  = fn(**args) if fn else f"simulated_result_{i}"
                success = True
                error   = None
            except Exception as e:
                result  = None
                success = False
                error   = str(e)

            step = AgentStep(
                step_index=i,
                thought=thought,
                tool_call=ToolCall(tool_name, args, result, success, error),
                observation=str(result)[:100],
                tokens_this_step=120,
                cost_this_step=120 * 0.00000015,
            )
            trace.steps.append(step)

        trace.final_answer = self._compose_answer(task, trace)
        trace.success      = True
        trace.termination  = "completed"
        return self._finalize(trace)

    def _think(self, task: dict, trace: AgentTrace, step_idx: int) -> str:
        """Simulated chain-of-thought reasoning."""
        if step_idx == 0:
            return (f"I need to complete: '{task['description'][:60]}'. "
                    f"I'll start with the first required tool.")
        if trace.steps:
            last_tool = trace.steps[-1].tool_call.tool_name if trace.steps[-1].tool_call else "?"
            return f"I've used {last_tool}. Moving to the next step."
        return "Continuing with the plan."

    def _select_tool(self, task: dict, step_idx: int, expected: list) -> str:
        """Select the tool for this step. In production: LLM decides."""
        return expected[step_idx] if step_idx < len(expected) else "format_output"

    def _build_args(self, task: dict, tool_name: str) -> dict:
        """Build tool arguments. In production: LLM generates JSON."""
        if tool_name in ("web_search", "database_query"):
            return {"query": task["description"]}
        return {"text": task["description"]}

    def _compose_answer(self, task: dict, trace: AgentTrace) -> str:
        """Compose final answer from observations. In production: LLM synthesises."""
        key_facts = task.get("key_facts", [])
        return "; ".join(key_facts) if key_facts else "Task completed successfully."


# ── Pattern 3: OpenAI function-calling stub ────────────────────────────────

class OpenAIAgentStub(BaseAgent):
    """
    Production template for a real OpenAI function-calling agent.

    Uncomment and fill in to use with a real API key.
    Set: OPENAI_API_KEY=sk-... in your environment.

    The eval framework doesn't care HOW the trace was produced —
    it only measures the trace. Wire any LLM here.
    """

    def __init__(self, model: str = "gpt-4o-mini"):
        super().__init__("OpenAIAgent", model_id=model)
        self.model = model

    def run(self, task: dict, tools: dict) -> AgentTrace:
        trace = self._base_trace(task)

        # ── Uncomment for real OpenAI integration ────────────
        #
        # import openai
        # client = openai.OpenAI()
        #
        # # Convert tools dict to OpenAI function specs
        # tool_specs = self._build_tool_specs(tools)
        #
        # messages = [{"role": "user", "content": task["description"]}]
        # max_iter = 10
        #
        # for step_idx in range(max_iter):
        #     response = client.chat.completions.create(
        #         model=self.model,
        #         messages=messages,
        #         tools=tool_specs,
        #         tool_choice="auto",
        #     )
        #     msg = response.choices[0].message
        #
        #     if not msg.tool_calls:
        #         # LLM chose to stop
        #         trace.final_answer = msg.content or ""
        #         trace.success = True
        #         trace.termination = "completed"
        #         break
        #
        #     for tc in msg.tool_calls:
        #         import json
        #         fn_name = tc.function.name
        #         fn_args = json.loads(tc.function.arguments)
        #         fn = tools.get(fn_name)
        #         result = fn(**fn_args) if fn else None
        #
        #         step = AgentStep(
        #             step_index=step_idx,
        #             thought=msg.content or "",
        #             tool_call=ToolCall(fn_name, fn_args, result, True),
        #             observation=str(result),
        #             tokens_this_step=response.usage.total_tokens // max(1, len(msg.tool_calls)),
        #             cost_this_step=0.0,
        #         )
        #         trace.steps.append(step)
        #
        #         # Add tool result back to messages
        #         messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})
        #
        # return self._finalize(trace)

        # ── Stub fallback (no API key needed) ────────────────
        trace.final_answer = "OpenAI agent stub — uncomment real integration above."
        trace.success = True
        trace.termination = "completed"
        return self._finalize(trace)

    def _build_tool_specs(self, tools: dict) -> list:
        """Convert tools dict to OpenAI function spec format."""
        specs = []
        for name in tools:
            specs.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": f"Call the {name} tool",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Input for the tool"}
                        },
                        "required": ["query"],
                    },
                }
            })
        return specs


def main():
    print("=" * 65)
    print("  AI Agent Autopsy — Custom Agent")
    print("=" * 65)

    TOOLS = get_tools()
    suite = EvalSuite(TASKS, TOOLS)

    custom_agents = [
        RuleBasedAgent(),
        SimulatedLLMAgent("gpt-4o-mini"),
    ]

    print(f"\n[Running {len(custom_agents)} custom agents on {len(TASKS)} tasks]\n")
    print(f"  {'Agent':<25} {'Score':>7} {'Pass Rate':>10} {'Tokens':>8}")
    print(f"  {'─'*55}")

    for agent in custom_agents:
        reset_state()
        report = suite.run(agent)
        print(f"  {agent.name:<25} {report.mean_score:>7.3f} "
              f"{report.pass_rate:>9.1%} {report.total_tokens:>8,}")

    # Compare against perfect baseline
    reset_state()
    from src.agent import PerfectAgent
    perfect = suite.run(PerfectAgent())
    print(f"  {'PerfectAgent (baseline)':<25} {perfect.mean_score:>7.3f} "
          f"{perfect.pass_rate:>9.1%} {perfect.total_tokens:>8,}")

    print(f"\n[Detailed RuleBasedAgent report]")
    reset_state()
    print(suite.run(RuleBasedAgent()).summary())

    print(f"\n[To wire a real LLM]")
    print(f"  1. Subclass BaseAgent")
    print(f"  2. Implement run(task, tools) → AgentTrace")
    print(f"  3. Pass to EvalSuite(TASKS, TOOLS).run(your_agent)")
    print(f"  4. The framework measures 15 metrics automatically")
    print(f"\n  See OpenAIAgentStub in this file for the full template.")


if __name__ == "__main__":
    main()
