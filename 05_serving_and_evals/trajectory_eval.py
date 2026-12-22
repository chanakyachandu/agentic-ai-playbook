"""
AgentOps Trajectory, Idempotency & Memory-Probe Evaluator.
100% Function-Based: Zero classes, pure Python functions for CI/CD agent gates.

Evaluates *how* an agent got to its answer — not just the final text:
1. Trajectory Evaluation: Tool precision, recall, sequence order & loop/deadlock detection.
2. Idempotency Audit: Verifies side-effecting tool retries carry reusable idempotency keys.
3. Planted-Fact Memory Probes: Scores long-context recall after compaction/summarization.
"""

from typing import Any, Dict, List, Optional


def detect_tool_loops(
    trace: List[Dict[str, Any]],
    max_consecutive_repeats: int = 2,
    max_steps: int = 8,
) -> Dict[str, Any]:
    """
    Detects runaway agent recursion, identical repeated tool calls, and step-budget overruns.
    Each trace step expects keys: {"tool": str, "args": dict (optional)}.
    """
    if len(trace) > max_steps:
        return {
            "has_loop": True,
            "reason": f"Exceeded step budget ({len(trace)} > {max_steps})",
            "step_count": len(trace),
        }

    consecutive = 1
    prev_sig = None
    for step in trace:
        args = step.get("args", {})
        sig = (step.get("tool", ""), tuple(sorted(args.items())))
        if sig == prev_sig and sig[0]:
            consecutive += 1
            if consecutive > max_consecutive_repeats:
                return {
                    "has_loop": True,
                    "reason": f"Repeated identical call '{sig[0]}' {consecutive}x consecutively",
                    "step_count": len(trace),
                }
        else:
            consecutive = 1
            prev_sig = sig

    return {"has_loop": False, "reason": None, "step_count": len(trace)}


def check_idempotency(
    trace: List[Dict[str, Any]],
    side_effect_tools: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Ensures every side-effecting tool call (refunds, emails, writes) carries a non-empty
    idempotency_key so retries never trigger duplicate actions.
    """
    risky = set(side_effect_tools or ["process_refund", "send_email", "charge_card", "write_db"])
    missing = []
    seen_keys: Dict[str, int] = {}

    for idx, step in enumerate(trace):
        tool = step.get("tool", "")
        if tool not in risky:
            continue
        key = step.get("idempotency_key") or step.get("args", {}).get("idempotency_key")
        if not key or not str(key).strip():
            missing.append({"step_index": idx, "tool": tool})
        else:
            seen_keys[str(key)] = seen_keys.get(str(key), 0) + 1

    return {
        "passed": len(missing) == 0,
        "missing_keys": missing,
        "reused_keys": {k: v for k, v in seen_keys.items() if v > 1},
    }


def evaluate_trajectory(
    trace: List[Dict[str, Any]],
    expected_tools: List[str],
    require_order: bool = False,
    max_steps: int = 8,
    side_effect_tools: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Scores an agent execution trace against expected tool calls, order, loop safety,
    and side-effect idempotency.
    """
    called = [s.get("tool", "") for s in trace if s.get("tool")]
    expected_set = set(expected_tools)
    called_set = set(called)

    hits = len(expected_set & called_set)
    tool_precision = round(hits / len(called_set), 4) if called_set else (1.0 if not expected_set else 0.0)
    tool_recall = round(hits / len(expected_set), 4) if expected_set else 1.0

    order_ok = True
    if require_order and expected_tools:
        pos = 0
        for t in called:
            if pos < len(expected_tools) and t == expected_tools[pos]:
                pos += 1
        order_ok = pos == len(expected_tools)

    loop_check = detect_tool_loops(trace, max_steps=max_steps)
    idem_check = check_idempotency(trace, side_effect_tools=side_effect_tools)

    passed = (
        tool_recall == 1.0
        and order_ok
        and not loop_check["has_loop"]
        and idem_check["passed"]
    )

    return {
        "tool_precision": tool_precision,
        "tool_recall": tool_recall,
        "order_ok": order_ok,
        "loop_detected": loop_check["has_loop"],
        "loop_reason": loop_check["reason"],
        "idempotency_ok": idem_check["passed"],
        "missing_idempotency": idem_check["missing_keys"],
        "passed": passed,
    }


def evaluate_memory_probes(probes: List[Dict[str, str]]) -> Dict[str, Any]:
    """
    Scores planted-fact recall probes after long-context compaction.
    Each probe expects: {"question": str, "expected_fact": str, "agent_answer": str}.
    """
    if not probes:
        return {"total": 0, "hits": 0, "recall": 0.0, "passed": False, "missed": []}

    hits = 0
    missed = []
    for p in probes:
        expected = p.get("expected_fact", "").strip().lower()
        answer = p.get("agent_answer", "").strip().lower()
        if expected and expected in answer:
            hits += 1
        else:
            missed.append({"question": p.get("question", ""), "expected_fact": p.get("expected_fact", "")})

    recall = round(hits / len(probes), 4)
    return {
        "total": len(probes),
        "hits": hits,
        "recall": recall,
        "passed": recall >= 0.8,
        "missed": missed,
    }


def run_agent_eval_suite(
    cases: List[Dict[str, Any]],
    pass_threshold_pct: float = 80.0,
) -> Dict[str, Any]:
    """Runs trajectory evaluations across a batch of golden agent cases for CI/CD gates."""
    details = []
    passed_count = 0
    for c in cases:
        res = evaluate_trajectory(
            trace=c.get("trace", []),
            expected_tools=c.get("expected_tools", []),
            require_order=c.get("require_order", False),
            max_steps=c.get("max_steps", 8),
        )
        if res["passed"]:
            passed_count += 1
        details.append({"name": c.get("name", "case"), "evaluation": res})

    total = len(cases)
    pass_rate = round((passed_count / total) * 100, 2) if total else 0.0
    return {
        "total_cases": total,
        "passed_cases": passed_count,
        "pass_rate_pct": pass_rate,
        "suite_passed": pass_rate >= pass_threshold_pct,
        "details": details,
    }
