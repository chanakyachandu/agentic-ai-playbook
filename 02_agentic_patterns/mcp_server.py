"""
Model Context Protocol (MCP)-Style Tool Server & Safe JSON-RPC Dispatcher.
100% Function-Based: Pure Python with zero mandatory external framework lock-in.

Exposes allowlisted order/policy tools with:
- Standard JSON Schema tool descriptors (`list_tools`)
- Strict allowlist + argument validation (`dispatch_mcp_request`)
- Optional `idempotency_key` deduplication for side-effecting tool calls
- Safe error envelopes (never leaks raw stack traces to the LLM)
"""

from typing import Any, Callable, Dict, List, Optional

try:
    from .tools import lookup_order, check_return_policy, calculate_refund, process_refund
except ImportError:
    from tools import lookup_order, check_return_policy, calculate_refund, process_refund


TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "lookup_order",
        "description": "Read-only lookup of a customer order by ID.",
        "read_only": True,
        "inputSchema": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
    {
        "name": "check_return_policy",
        "description": "Read-only lookup of return window and restocking fee for a product category.",
        "read_only": True,
        "inputSchema": {
            "type": "object",
            "properties": {"category": {"type": "string"}},
            "required": ["category"],
        },
    },
    {
        "name": "calculate_refund",
        "description": "Pure calculation of net refund USD after restocking fee.",
        "read_only": True,
        "inputSchema": {
            "type": "object",
            "properties": {
                "unit_price": {"type": "number"},
                "restocking_fee_pct": {"type": "number"},
            },
            "required": ["unit_price", "restocking_fee_pct"],
        },
    },
    {
        "name": "process_refund",
        "description": "Side-effecting refund action (requires idempotency_key and HITL gate > $500).",
        "read_only": False,
        "requires_idempotency_key": True,
        "inputSchema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "refund_amount": {"type": "number"},
                "reason": {"type": "string"},
                "idempotency_key": {"type": "string"},
            },
            "required": ["order_id", "refund_amount", "reason", "idempotency_key"],
        },
    },
]

_TOOL_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "lookup_order": lookup_order,
    "check_return_policy": check_return_policy,
    "calculate_refund": calculate_refund,
    "process_refund": process_refund,
}

_SCHEMA_MAP: Dict[str, Dict[str, Any]] = {s["name"]: s for s in TOOL_SCHEMAS}


def list_tools(read_only_only: bool = False) -> List[Dict[str, Any]]:
    """Returns MCP-compatible JSON Schema tool descriptors."""
    if read_only_only:
        return [s for s in TOOL_SCHEMAS if s.get("read_only", False)]
    return list(TOOL_SCHEMAS)


def _rpc_error(req_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def dispatch_mcp_request(
    request: Dict[str, Any],
    idempotency_store: Optional[Dict[str, Dict[str, Any]]] = None,
    read_only_mode: bool = False,
) -> Dict[str, Any]:
    """
    Handles MCP-style JSON-RPC 2.0 requests (`tools/list`, `tools/call`).
    Enforces allowlist, read-only mode, required args, and idempotent replay.
    """
    req_id = request.get("id")
    method = request.get("method")

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": list_tools(read_only_mode)}}

    if method != "tools/call":
        return _rpc_error(req_id, -32601, f"Unsupported method: {method}")

    params = request.get("params") or {}
    name = params.get("name", "")
    args = dict(params.get("arguments") or {})

    if name not in _TOOL_REGISTRY:
        return _rpc_error(req_id, -32602, f"Tool not allowlisted: {name}")

    schema = _SCHEMA_MAP[name]
    if read_only_mode and not schema.get("read_only", False):
        return _rpc_error(req_id, -32001, f"Tool '{name}' blocked in read-only mode")

    required = schema["inputSchema"].get("required", [])
    missing = [k for k in required if k not in args or args[k] in (None, "")]
    if missing:
        return _rpc_error(req_id, -32602, f"Missing required arguments: {missing}")

    idem_key = None
    if schema.get("requires_idempotency_key"):
        idem_key = str(args.pop("idempotency_key")).strip()
        if idempotency_store is not None and idem_key in idempotency_store:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"replayed": True, "idempotency_key": idem_key, "content": idempotency_store[idem_key]},
            }

    try:
        output = _TOOL_REGISTRY[name](**args)
    except Exception as exc:
        return _rpc_error(req_id, -32000, f"Tool execution failed: {type(exc).__name__}")

    if idem_key is not None and idempotency_store is not None:
        idempotency_store[idem_key] = output

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {"replayed": False, "content": output},
    }
