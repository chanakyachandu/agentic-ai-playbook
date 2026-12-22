"""Unit tests for MCP-style JSON-RPC tool server & safe dispatcher."""

import importlib

mcp = importlib.import_module("02_agentic_patterns.mcp_server")


def test_tools_list_all_and_read_only():
    all_tools = mcp.dispatch_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    ro_tools = mcp.dispatch_mcp_request(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, read_only_mode=True
    )
    assert len(all_tools["result"]["tools"]) == 4
    ro_names = [t["name"] for t in ro_tools["result"]["tools"]]
    assert "process_refund" not in ro_names
    assert "lookup_order" in ro_names


def test_tools_call_calculate_refund():
    res = mcp.dispatch_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "calculate_refund",
                "arguments": {"unit_price": 1000.0, "restocking_fee_pct": 0.15},
            },
        }
    )
    assert res["result"]["content"]["net_refund_usd"] == 850.0
    assert res["result"]["replayed"] is False


def test_blocks_unallowlisted_tool_and_read_only_write():
    bad = mcp.dispatch_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "drop_database", "arguments": {}},
        }
    )
    assert bad["error"]["code"] == -32602

    blocked = mcp.dispatch_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "process_refund",
                "arguments": {
                    "order_id": "ORD-1",
                    "refund_amount": 100.0,
                    "reason": "test",
                    "idempotency_key": "k-1",
                },
            },
        },
        read_only_mode=True,
    )
    assert blocked["error"]["code"] == -32001


def test_requires_idempotency_key_and_replays_cleanly():
    missing = mcp.dispatch_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "process_refund",
                "arguments": {"order_id": "ORD-1", "refund_amount": 100.0, "reason": "damaged"},
            },
        }
    )
    assert missing["error"]["code"] == -32602

    store = {}
    req = {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {
            "name": "process_refund",
            "arguments": {
                "order_id": "ORD-1",
                "refund_amount": 100.0,
                "reason": "damaged",
                "idempotency_key": "ref-777",
            },
        },
    }
    first = mcp.dispatch_mcp_request(req, idempotency_store=store)
    second = mcp.dispatch_mcp_request(req, idempotency_store=store)
    assert first["result"]["replayed"] is False
    assert first["result"]["content"]["status"] == "APPROVED"
    assert second["result"]["replayed"] is True
    assert second["result"]["content"] == first["result"]["content"]


def test_unsupported_method_returns_rpc_error():
    res = mcp.dispatch_mcp_request({"jsonrpc": "2.0", "id": 8, "method": "resources/hack"})
    assert res["error"]["code"] == -32601
