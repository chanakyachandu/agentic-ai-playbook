"""Unit tests for AgentOps Trajectory, Idempotency & Memory-Probe Evaluator."""

import importlib

traj = importlib.import_module("05_serving_and_evals.trajectory_eval")


def test_trajectory_happy_path():
    trace = [
        {"tool": "lookup_order", "args": {"order_id": "ORD-1"}},
        {"tool": "check_policy", "args": {"sku": "LAPTOP"}},
        {"tool": "process_refund", "args": {"amount": 250}, "idempotency_key": "idem-001"},
    ]
    res = traj.evaluate_trajectory(
        trace,
        expected_tools=["lookup_order", "check_policy", "process_refund"],
        require_order=True,
    )
    assert res["passed"] is True
    assert res["tool_precision"] == 1.0
    assert res["tool_recall"] == 1.0
    assert res["order_ok"] is True
    assert res["idempotency_ok"] is True
    assert res["loop_detected"] is False


def test_trajectory_catches_wrong_order():
    trace = [
        {"tool": "process_refund", "args": {"amount": 250}, "idempotency_key": "k1"},
        {"tool": "lookup_order", "args": {"order_id": "ORD-1"}},
    ]
    res = traj.evaluate_trajectory(
        trace,
        expected_tools=["lookup_order", "process_refund"],
        require_order=True,
    )
    assert res["order_ok"] is False
    assert res["passed"] is False


def test_detect_tool_loops_catches_repeats():
    trace = [
        {"tool": "search_kb", "args": {"q": "warranty"}},
        {"tool": "search_kb", "args": {"q": "warranty"}},
        {"tool": "search_kb", "args": {"q": "warranty"}},
    ]
    chk = traj.detect_tool_loops(trace, max_consecutive_repeats=2)
    assert chk["has_loop"] is True
    assert "3x" in chk["reason"]


def test_detect_tool_loops_catches_step_overrun():
    trace = [{"tool": f"t{i}"} for i in range(9)]
    chk = traj.detect_tool_loops(trace, max_steps=8)
    assert chk["has_loop"] is True
    assert "step budget" in chk["reason"]


def test_idempotency_flags_missing_key_on_side_effect():
    trace = [
        {"tool": "lookup_order", "args": {"order_id": "ORD-1"}},
        {"tool": "process_refund", "args": {"amount": 400}},
    ]
    chk = traj.check_idempotency(trace)
    assert chk["passed"] is False
    assert chk["missing_keys"] == [{"step_index": 1, "tool": "process_refund"}]


def test_idempotency_tracks_reused_keys_on_retry():
    trace = [
        {"tool": "process_refund", "args": {"amount": 400}, "idempotency_key": "ref-42"},
        {"tool": "process_refund", "args": {"amount": 400}, "idempotency_key": "ref-42"},
    ]
    chk = traj.check_idempotency(trace)
    assert chk["passed"] is True
    assert chk["reused_keys"] == {"ref-42": 2}


def test_memory_probes_scoring():
    probes = [
        {"question": "Budget?", "expected_fact": "50000", "agent_answer": "Your budget is 50000."},
        {"question": "DB?", "expected_fact": "postgres", "agent_answer": "We chose Postgres."},
        {"question": "Deadline?", "expected_fact": "March 14", "agent_answer": "I don't recall."},
    ]
    res = traj.evaluate_memory_probes(probes)
    assert res["total"] == 3
    assert res["hits"] == 2
    assert res["recall"] == 0.6667
    assert res["passed"] is False
    assert len(res["missed"]) == 1


def test_agent_eval_suite_gate():
    cases = [
        {
            "name": "good",
            "trace": [{"tool": "lookup_order"}],
            "expected_tools": ["lookup_order"],
        },
        {
            "name": "bad",
            "trace": [{"tool": "other_tool"}],
            "expected_tools": ["lookup_order"],
        },
    ]
    suite = traj.run_agent_eval_suite(cases, pass_threshold_pct=80.0)
    assert suite["total_evaluated" if "total_evaluated" in suite else "total_cases"] == 2
    assert suite["passed_cases"] == 1
    assert suite["suite_passed"] is False
