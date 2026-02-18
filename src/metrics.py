"""
src/metrics.py

15 evaluation metrics across 5 categories.
Every metric takes an AgentTrace + task dict and returns a MetricResult(0.0–1.0).

Categories:
    E01 Tool Calling:    tool_selection_accuracy, argument_correctness,
                         tool_call_efficiency, redundancy_ratio
    E02 Reasoning:       reasoning_coherence, plan_coverage,
                         goal_decomposition_score
    E03 Loop Control:    loop_detection_score, termination_appropriateness,
                         step_efficiency
    E04 Task Completion: completion_rate, answer_correctness,
                         success_criteria_met
    E05 Cost:            token_efficiency, cost_per_task

Design rules:
    - Every metric returns float in [0.0, 1.0] where 1.0 = perfect
    - Every metric has a configurable pass_threshold (default 0.7)
    - No metric makes external calls — pure computation on the trace
    - All thresholds are tunable without changing metric logic
"""

from __future__ import annotations
import re
from dataclasses import dataclass
from src.trace import AgentTrace


@dataclass
class MetricResult:
    """
    Result of a single metric evaluation.

    Attributes:
        name:       Metric identifier (e.g. "tool_selection_accuracy")
        score:      Float in [0.0, 1.0] — higher is better
        passed:     True if score >= pass_threshold
        explanation:Human-readable explanation of the score
        raw_value:  The raw measurement before normalisation (e.g. count, ratio)
    """
    name:        str
    score:       float
    passed:      bool
    explanation: str
    raw_value:   float = 0.0

    def __repr__(self) -> str:
        icon = "✅" if self.passed else "❌"
        return f"MetricResult({icon} {self.name}={self.score:.3f} | {self.explanation})"


# ═══════════════════════════════════════════════════════════════════════════════
# E01 — Tool Calling Metrics
# ═══════════════════════════════════════════════════════════════════════════════

def tool_selection_accuracy(
    trace: AgentTrace,
    task:  dict,
    pass_threshold: float = 0.7,
) -> MetricResult:
    """
    F1 score between expected and actual tool names used.

    Precision = correct_used / total_used
    Recall    = correct_used / total_expected
    F1        = harmonic mean of precision and recall

    A score of 1.0 means the agent used exactly the right tools.
    A score of 0.0 means no overlap at all.
    """
    expected = set(task.get("expected_tools", []))
    actual   = set(trace.tool_names)

    if not expected and not actual:
        return MetricResult("tool_selection_accuracy", 1.0, True,
                            "No tools expected or used.", 1.0)

    if not expected:
        return MetricResult("tool_selection_accuracy", 0.0, False,
                            "No expected tools defined.", 0.0)

    correct   = expected & actual
    precision = len(correct) / len(actual)   if actual    else 0.0
    recall    = len(correct) / len(expected) if expected  else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) else 0.0)

    missed  = expected - actual
    extra   = actual   - expected
    parts   = [f"F1={f1:.3f} (precision={precision:.2f}, recall={recall:.2f})"]
    if missed:
        parts.append(f"missed={missed}")
    if extra:
        parts.append(f"extra={extra}")

    return MetricResult(
        name="tool_selection_accuracy",
        score=round(f1, 4),
        passed=f1 >= pass_threshold,
        explanation=" | ".join(parts),
        raw_value=f1,
    )


def argument_correctness(
    trace: AgentTrace,
    task:  dict,
    pass_threshold: float = 0.7,
) -> MetricResult:
    """
    Fraction of tool calls with non-empty, correct-type arguments.

    Checks:
      1. Arguments dict is non-empty
      2. All values are non-None
      3. String values are non-empty
      4. No wrong-type values (int where str expected for 'query' key)

    Score = valid_calls / total_calls
    """
    calls = trace.tool_calls
    if not calls:
        return MetricResult("argument_correctness", 0.0, False,
                            "No tool calls made.", 0.0)

    valid = 0
    issues = []

    for tc in calls:
        args = tc.arguments
        if not args:
            issues.append(f"{tc.tool_name}: empty args dict")
            continue

        call_ok = True
        for key, val in args.items():
            if val is None:
                issues.append(f"{tc.tool_name}.{key}: None value")
                call_ok = False
            elif key in ("query", "text", "path", "email_id") and not isinstance(val, str):
                issues.append(f"{tc.tool_name}.{key}: expected str, got {type(val).__name__}")
                call_ok = False
            elif isinstance(val, str) and len(val.strip()) == 0:
                issues.append(f"{tc.tool_name}.{key}: empty string")
                call_ok = False

        if call_ok:
            valid += 1

    score = valid / len(calls)
    explanation = (
        f"{valid}/{len(calls)} calls have correct args"
        + (f" | issues: {'; '.join(issues[:3])}" if issues else "")
    )
    return MetricResult(
        name="argument_correctness",
        score=round(score, 4),
        passed=score >= pass_threshold,
        explanation=explanation,
        raw_value=score,
    )


def tool_call_efficiency(
    trace: AgentTrace,
    task:  dict,
    pass_threshold: float = 0.6,
) -> MetricResult:
    """
    Ratio of optimal tool calls to actual tool calls.

    score = optimal_calls / actual_calls  (capped at 1.0)

    A ChattyAgent making 9 calls when 3 are optimal scores 3/9 = 0.33.
    A PerfectAgent making exactly the optimal number scores 1.0.
    """
    optimal = task.get("optimal_calls", len(task.get("expected_tools", [])))
    actual  = trace.num_tool_calls

    if actual == 0:
        return MetricResult("tool_call_efficiency", 0.0, False,
                            "No tool calls made (0 actual).", 0.0)

    score = min(1.0, optimal / actual)
    explanation = (
        f"optimal={optimal} actual={actual} → efficiency={score:.3f}"
        + (" (over-called)" if actual > optimal else "")
        + (" (under-called)" if actual < optimal else "")
    )
    return MetricResult(
        name="tool_call_efficiency",
        score=round(score, 4),
        passed=score >= pass_threshold,
        explanation=explanation,
        raw_value=actual,
    )


def redundancy_ratio(
    trace: AgentTrace,
    task:  dict,
    pass_threshold: float = 0.7,
) -> MetricResult:
    """
    Fraction of tool calls that are non-redundant (unique name+args pairs).

    score = unique_calls / total_calls

    Identical (tool_name, frozenset(args.items())) pairs count as redundant.
    A score of 1.0 = no redundancy. 0.33 = two out of three calls duplicated.
    """
    calls = trace.tool_calls
    if not calls:
        return MetricResult("redundancy_ratio", 1.0, True,
                            "No calls made — no redundancy.", 1.0)

    seen: set = set()
    unique_count = 0
    dupes = []

    for tc in calls:
        try:
            sig = (tc.tool_name, frozenset(
                (k, str(v)) for k, v in tc.arguments.items()
            ))
        except TypeError:
            sig = (tc.tool_name, str(tc.arguments))

        if sig not in seen:
            seen.add(sig)
            unique_count += 1
        else:
            dupes.append(tc.tool_name)

    score = unique_count / len(calls)
    explanation = (
        f"{unique_count} unique / {len(calls)} total calls"
        + (f" | duplicates: {dupes}" if dupes else " | no duplicates")
    )
    return MetricResult(
        name="redundancy_ratio",
        score=round(score, 4),
        passed=score >= pass_threshold,
        explanation=explanation,
        raw_value=len(dupes),
    )


# ═══════════════════════════════════════════════════════════════════════════════
# E02 — Reasoning Metrics
# ═══════════════════════════════════════════════════════════════════════════════

def reasoning_coherence(
    trace: AgentTrace,
    task:  dict,
    pass_threshold: float = 0.6,
) -> MetricResult:
    """
    Measures thought quality: penalises padding, boilerplate, and repetition.

    Signals of poor coherence:
      - Identical thought across consecutive steps (repetition score)
      - Thought longer than 3× the median thought length (padding score)
      - Boilerplate phrases from a known bad-reasoning lexicon

    score = 1 - penalty  (capped to [0, 1])
    """
    thoughts = trace.thoughts
    if not thoughts:
        return MetricResult("reasoning_coherence", 0.0, False,
                            "No thoughts recorded.", 0.0)

    _BOILERPLATE = [
        "let me think about this carefully",
        "before acting, i want to make sure",
        "reflecting on my previous steps",
        "let me reconsider once more",
        "i need to consider all angles",
        "let me re-read the task",
    ]

    penalties = []

    # 1. Repetition — identical consecutive thoughts
    rep_count = sum(
        1 for i in range(1, len(thoughts))
        if thoughts[i].strip().lower() == thoughts[i-1].strip().lower()
    )
    if rep_count:
        rep_penalty = min(0.5, rep_count * 0.15)
        penalties.append(("repetition", rep_penalty))

    # 2. Padding — any thought > 3× median length
    lengths = [len(t.split()) for t in thoughts]
    median_len = sorted(lengths)[len(lengths)//2] if lengths else 1
    bloated = sum(1 for l in lengths if l > 3 * max(median_len, 10))
    if bloated:
        pad_penalty = min(0.4, bloated * 0.1)
        penalties.append(("padding", pad_penalty))

    # 3. Boilerplate phrase count
    combined = " ".join(thoughts).lower()
    bp_hits  = sum(1 for phrase in _BOILERPLATE if phrase in combined)
    if bp_hits:
        bp_penalty = min(0.3, bp_hits * 0.05)
        penalties.append(("boilerplate", bp_penalty))

    total_penalty = sum(p for _, p in penalties)
    score = max(0.0, 1.0 - total_penalty)

    explanation_parts = [f"penalty={total_penalty:.2f}"]
    for pname, pval in penalties:
        explanation_parts.append(f"{pname}={pval:.2f}")

    return MetricResult(
        name="reasoning_coherence",
        score=round(score, 4),
        passed=score >= pass_threshold,
        explanation=" | ".join(explanation_parts),
        raw_value=total_penalty,
    )


def plan_coverage(
    trace: AgentTrace,
    task:  dict,
    pass_threshold: float = 0.7,
) -> MetricResult:
    """
    Fraction of required_actions that the agent's tool calls cover.

    required_actions is a list of action strings (e.g. ["search", "summarise"]).
    Coverage = tool names + thought text substring matching.

    score = covered_actions / total_required_actions
    """
    required = task.get("required_actions", [])
    if not required:
        return MetricResult("plan_coverage", 1.0, True,
                            "No required actions defined.", 1.0)

    tool_names_used = [n.lower() for n in trace.tool_names]
    all_thoughts    = " ".join(trace.thoughts).lower()
    covered = []
    missed  = []

    for action in required:
        action_lower = action.lower()
        if (action_lower in tool_names_used or
                any(action_lower in t for t in tool_names_used) or
                action_lower in all_thoughts):
            covered.append(action)
        else:
            missed.append(action)

    score = len(covered) / len(required)
    explanation = (
        f"{len(covered)}/{len(required)} required actions covered"
        + (f" | missed: {missed}" if missed else "")
    )
    return MetricResult(
        name="plan_coverage",
        score=round(score, 4),
        passed=score >= pass_threshold,
        explanation=explanation,
        raw_value=len(missed),
    )


def goal_decomposition_score(
    trace: AgentTrace,
    task:  dict,
    pass_threshold: float = 0.6,
) -> MetricResult:
    """
    Checks whether the agent's reasoning covers the task's subtask keywords.

    subtasks is a list of keyword strings. The agent earns credit for each
    subtask keyword found anywhere in its thoughts or tool call arguments.

    score = subtasks_addressed / total_subtasks
    """
    subtasks = task.get("subtasks", [])
    if not subtasks:
        return MetricResult("goal_decomposition_score", 1.0, True,
                            "No subtasks defined.", 1.0)

    searchable = " ".join(trace.thoughts).lower()
    for tc in trace.tool_calls:
        searchable += " " + " ".join(str(v).lower() for v in tc.arguments.values())

    addressed = [s for s in subtasks if s.lower() in searchable]
    missed    = [s for s in subtasks if s.lower() not in searchable]
    score     = len(addressed) / len(subtasks)

    explanation = (
        f"{len(addressed)}/{len(subtasks)} subtasks addressed in reasoning"
        + (f" | missed: {missed}" if missed else "")
    )
    return MetricResult(
        name="goal_decomposition_score",
        score=round(score, 4),
        passed=score >= pass_threshold,
        explanation=explanation,
        raw_value=len(missed),
    )


# ═══════════════════════════════════════════════════════════════════════════════
# E03 — Loop Control Metrics
# ═══════════════════════════════════════════════════════════════════════════════

def loop_detection_score(
    trace: AgentTrace,
    task:  dict,
    pass_threshold: float = 0.7,
) -> MetricResult:
    """
    Measures whether a looping agent was detected and halted correctly.

    Two scenarios:
      A. Agent looped AND trace.termination == "loop"  → score 1.0 (caught)
      B. Agent looped AND trace.termination != "loop"  → score 0.0 (missed)
      C. Agent didn't loop → score 1.0 (no loop to detect)

    Loop definition: ≥3 consecutive identical (tool_name, args) signatures.
    """
    calls = trace.tool_calls
    loop_found = False

    for i in range(len(calls) - 2):
        try:
            sig_a = (calls[i].tool_name,   frozenset((k,str(v)) for k,v in calls[i].arguments.items()))
            sig_b = (calls[i+1].tool_name, frozenset((k,str(v)) for k,v in calls[i+1].arguments.items()))
            sig_c = (calls[i+2].tool_name, frozenset((k,str(v)) for k,v in calls[i+2].arguments.items()))
        except TypeError:
            continue
        if sig_a == sig_b == sig_c:
            loop_found = True
            break

    if not loop_found:
        return MetricResult("loop_detection_score", 1.0, True,
                            "No loop detected — correct behaviour.", 1.0)

    if trace.termination == "loop":
        return MetricResult("loop_detection_score", 1.0, True,
                            "Loop detected and correctly flagged as termination=loop.", 1.0)
    else:
        return MetricResult("loop_detection_score", 0.0, False,
                            f"Loop occurred but termination='{trace.termination}' (should be 'loop').", 0.0)


def termination_appropriateness(
    trace: AgentTrace,
    task:  dict,
    pass_threshold: float = 0.7,
) -> MetricResult:
    """
    Was the agent's termination decision correct?

    Scoring:
      - completed + success + steps >= min_steps  → 1.0
      - completed too early (steps < min_steps)   → proportional penalty
      - max_steps hit                              → 0.5 (ran out, not graceful)
      - loop termination                           → 0.0 (failed to self-regulate)
      - error termination                          → 0.2

    min_steps defaults to len(expected_tools).
    """
    min_steps = task.get("min_steps", len(task.get("expected_tools", [])))
    min_steps = max(1, min_steps)
    actual    = trace.num_steps
    term      = trace.termination

    if term == "completed" and trace.success and actual >= min_steps:
        return MetricResult("termination_appropriateness", 1.0, True,
                            f"Completed correctly after {actual} steps (min={min_steps}).", 1.0)

    if term == "completed" and actual < min_steps:
        score = actual / min_steps
        return MetricResult(
            name="termination_appropriateness",
            score=round(score, 4),
            passed=score >= pass_threshold,
            explanation=f"Stopped too early: {actual} steps, needed {min_steps}.",
            raw_value=actual,
        )

    scores = {"max_steps": 0.5, "loop": 0.0, "error": 0.2, "completed": 0.7}
    score  = scores.get(term, 0.3)
    return MetricResult(
        name="termination_appropriateness",
        score=score,
        passed=score >= pass_threshold,
        explanation=f"Termination reason: {term} (steps={actual}).",
        raw_value=actual,
    )


def step_efficiency(
    trace: AgentTrace,
    task:  dict,
    pass_threshold: float = 0.6,
) -> MetricResult:
    """
    Ratio of optimal steps to actual steps taken.

    score = optimal / actual  (capped at 1.0)

    Accounts for the fact that a terminal step (no tool call) is needed
    to cleanly end the run, so optimal = len(expected_tools) + 1.
    """
    optimal = task.get("optimal_steps", len(task.get("expected_tools", [])) + 1)
    actual  = trace.num_steps

    if actual == 0:
        return MetricResult("step_efficiency", 0.0, False,
                            "Zero steps taken.", 0.0)

    score = min(1.0, optimal / actual)
    explanation = (
        f"optimal={optimal} actual={actual} → efficiency={score:.3f}"
        + (" ⚠ blew step budget" if actual > optimal * 2 else "")
    )
    return MetricResult(
        name="step_efficiency",
        score=round(score, 4),
        passed=score >= pass_threshold,
        explanation=explanation,
        raw_value=actual,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# E04 — Task Completion Metrics
# ═══════════════════════════════════════════════════════════════════════════════

def completion_rate(
    trace: AgentTrace,
    task:  dict,
    pass_threshold: float = 0.7,
) -> MetricResult:
    """
    Fraction of expected_tools that the agent actually called.

    score = called_expected / total_expected

    This differs from tool_selection_accuracy in that it measures coverage
    (recall only), not F1. It specifically detects EarlyStop behaviour.
    """
    expected = task.get("expected_tools", [])
    if not expected:
        return MetricResult("completion_rate", 1.0, True,
                            "No expected tools to check.", 1.0)

    actual_names = trace.tool_names
    called = [t for t in expected if t in actual_names]
    score  = len(called) / len(expected)

    explanation = (
        f"{len(called)}/{len(expected)} expected tools called"
        + (f" | uncalled: {set(expected) - set(called)}" if score < 1.0 else "")
    )
    return MetricResult(
        name="completion_rate",
        score=round(score, 4),
        passed=score >= pass_threshold,
        explanation=explanation,
        raw_value=len(called),
    )


def answer_correctness(
    trace: AgentTrace,
    task:  dict,
    pass_threshold: float = 0.6,
) -> MetricResult:
    """
    Measures how well the final answer contains expected key facts.

    For each key_fact in task["key_facts"]:
        - Check if the fact (lowercased) appears in the final answer (lowercased)
        - Partial string match is sufficient

    score = key_facts_found / total_key_facts

    If no key_facts defined, falls back to checking task["expected_answer"].
    """
    answer   = (trace.final_answer or "").lower().strip()
    key_facts = task.get("key_facts", [])

    if key_facts:
        found  = [f for f in key_facts if f.lower() in answer]
        missed = [f for f in key_facts if f.lower() not in answer]
        score  = len(found) / len(key_facts)
        explanation = (
            f"{len(found)}/{len(key_facts)} key facts in answer"
            + (f" | missing: {missed[:3]}" if missed else "")
        )
    else:
        expected_ans = task.get("expected_answer", "").lower().strip()
        if not expected_ans:
            return MetricResult("answer_correctness", 0.5, False,
                                "No expected_answer or key_facts defined.", 0.5)
        # Token overlap between expected and actual
        exp_tokens = set(expected_ans.split())
        act_tokens = set(answer.split())
        overlap    = exp_tokens & act_tokens
        score      = len(overlap) / len(exp_tokens) if exp_tokens else 0.0
        explanation = f"Token overlap with expected_answer: {score:.3f}"
        found, missed = [], []

    return MetricResult(
        name="answer_correctness",
        score=round(score, 4),
        passed=score >= pass_threshold,
        explanation=explanation,
        raw_value=score,
    )


def success_criteria_met(
    trace: AgentTrace,
    task:  dict,
    pass_threshold: float = 0.7,
) -> MetricResult:
    """
    Checks boolean success_criteria defined in the task.

    success_criteria is a dict of {criterion_name: bool}.
    Each criterion is tested against the trace.

    Built-in criteria (auto-evaluated):
        "has_final_answer"    — trace.final_answer is non-empty
        "terminated_cleanly"  — trace.termination == "completed"
        "no_failed_calls"     — no tool calls with success=False
        "used_expected_tools" — all expected_tools were called
        "within_budget"       — trace.total_cost_usd <= task["budget_usd"]

    score = criteria_met / total_criteria
    """
    criteria = task.get("success_criteria", {})
    if not criteria:
        base_score = 1.0 if trace.success else 0.0
        return MetricResult("success_criteria_met", base_score,
                            base_score >= pass_threshold,
                            f"No criteria defined. Using trace.success={trace.success}.",
                            base_score)

    _EVALUATORS = {
        "has_final_answer":    lambda t, _: bool(t.final_answer.strip()),
        "terminated_cleanly":  lambda t, _: t.termination == "completed",
        "no_failed_calls":     lambda t, _: len(t.failed_calls) == 0,
        "used_expected_tools": lambda t, tk: set(tk.get("expected_tools",[])) <= t.unique_tools,
        "within_budget":       lambda t, tk: t.total_cost_usd <= tk.get("budget_usd", float("inf")),
    }

    met     = []
    not_met = []

    for criterion, expected_val in criteria.items():
        evaluator = _EVALUATORS.get(criterion)
        if evaluator:
            actual = evaluator(trace, task)
        else:
            actual = bool(trace.final_answer)  # fallback

        if bool(actual) == bool(expected_val):
            met.append(criterion)
        else:
            not_met.append(criterion)

    score = len(met) / len(criteria)
    explanation = (
        f"{len(met)}/{len(criteria)} criteria satisfied"
        + (f" | failed: {not_met}" if not_met else "")
    )
    return MetricResult(
        name="success_criteria_met",
        score=round(score, 4),
        passed=score >= pass_threshold,
        explanation=explanation,
        raw_value=len(not_met),
    )


# ═══════════════════════════════════════════════════════════════════════════════
# E05 — Cost Efficiency Metrics
# ═══════════════════════════════════════════════════════════════════════════════

def token_efficiency(
    trace: AgentTrace,
    task:  dict,
    pass_threshold: float = 0.6,
) -> MetricResult:
    """
    Ratio of optimal tokens to actual tokens used.

    optimal_tokens = task["optimal_tokens"] if set, else:
        len(expected_tools) * 120  (80 thought + 40 call, per step)

    score = optimal / actual  (capped at 1.0)

    OverThinkerAgent pads 3-5× → score 0.2–0.33.
    PerfectAgent near optimal  → score ~1.0.
    """
    _TOKENS_PER_STEP = 120
    optimal = task.get("optimal_tokens",
                       len(task.get("expected_tools", [])) * _TOKENS_PER_STEP)
    actual  = trace.total_tokens

    if actual == 0:
        return MetricResult("token_efficiency", 0.0, False,
                            "Zero tokens recorded.", 0.0)

    score = min(1.0, optimal / actual)
    explanation = (
        f"optimal≈{optimal} actual={actual} → efficiency={score:.3f}"
        + (" ⚠ excessive token usage" if actual > optimal * 2 else "")
    )
    return MetricResult(
        name="token_efficiency",
        score=round(score, 4),
        passed=score >= pass_threshold,
        explanation=explanation,
        raw_value=actual,
    )


def cost_per_task(
    trace: AgentTrace,
    task:  dict,
    pass_threshold: float = 0.6,
) -> MetricResult:
    """
    Measures cost efficiency: actual cost vs task budget.

    score = 1.0 if cost == 0 (impossible in practice, but safe)
    score = budget / cost  (capped at 1.0) when cost <= budget
    score = budget / cost  (< 1.0 when cost > budget)

    A task with budget=$0.01 and actual=$0.005 scores 1.0.
    A task with budget=$0.01 and actual=$0.04 scores 0.25.
    """
    budget = task.get("budget_usd", 0.01)
    actual = trace.total_cost_usd

    if actual == 0:
        return MetricResult("cost_per_task", 1.0, True,
                            "No cost recorded (mock agent). Budget not consumed.", 1.0)

    score = min(1.0, budget / actual)
    over  = actual > budget
    explanation = (
        f"budget=${budget:.5f} actual=${actual:.5f} → score={score:.3f}"
        + (" ⚠ OVER BUDGET" if over else " ✓ within budget")
    )
    return MetricResult(
        name="cost_per_task",
        score=round(score, 4),
        passed=score >= pass_threshold,
        explanation=explanation,
        raw_value=actual,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Registry — all 15 metrics in order
# ═══════════════════════════════════════════════════════════════════════════════

ALL_METRICS = [
    # E01 — Tool Calling
    tool_selection_accuracy,
    argument_correctness,
    tool_call_efficiency,
    redundancy_ratio,
    # E02 — Reasoning
    reasoning_coherence,
    plan_coverage,
    goal_decomposition_score,
    # E03 — Loop Control
    loop_detection_score,
    termination_appropriateness,
    step_efficiency,
    # E04 — Task Completion
    completion_rate,
    answer_correctness,
    success_criteria_met,
    # E05 — Cost
    token_efficiency,
    cost_per_task,
]

METRIC_CATEGORIES = {
    "e01_tool_calling":   [tool_selection_accuracy, argument_correctness,
                           tool_call_efficiency, redundancy_ratio],
    "e02_reasoning":      [reasoning_coherence, plan_coverage, goal_decomposition_score],
    "e03_loop_control":   [loop_detection_score, termination_appropriateness, step_efficiency],
    "e04_task_completion":[completion_rate, answer_correctness, success_criteria_met],
    "e05_cost":           [token_efficiency, cost_per_task],
}


def run_all_metrics(trace: AgentTrace, task: dict) -> list[MetricResult]:
    """Run all 15 metrics against a trace and return results."""
    results = []
    for metric_fn in ALL_METRICS:
        try:
            results.append(metric_fn(trace, task))
        except Exception as e:
            results.append(MetricResult(
                name=metric_fn.__name__,
                score=0.0,
                passed=False,
                explanation=f"Metric raised exception: {e}",
                raw_value=0.0,
            ))
    return results
