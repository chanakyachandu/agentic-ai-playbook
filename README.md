# 🤖 Agentic AI Playbook: Production Multi-Agent Systems & Advanced RAG

[![CI](https://github.com/chanakyachandu/agentic-ai-playbook/actions/workflows/ci.yml/badge.svg)](https://github.com/chanakyachandu/agentic-ai-playbook/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/Tests-78%20Passing-brightgreen.svg)](tests/)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![AI-Core](https://img.shields.io/badge/LLM-Google%20Gemini-orange.svg)](https://ai.google.dev/)
[![Schema](https://img.shields.io/badge/Architecture-100%25%20Function--Based-green.svg)](01_advanced_rag/)
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

An enterprise-ready blueprint and reference hub for building, evaluating, and deploying **Agentic AI Systems**, **Autonomous ReAct Agents**, and **Production-Grade Hybrid RAG Pipelines** using Google Gemini, Pydantic, and DuckDB — **100% runnable on standard CPU (`$0` cloud cost, `78/78` tests passing in `1.2s` offline via `conftest.py`)**.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    %% Step 1: Request
    CUST["👤 1. Customer Message<br/><i>'Can I return order ORD-2026-1001 for a refund?'</i>"]
    
    %% Step 2: Guard & Memory
    FRONT["🛡️ 2. Safe Front Desk (Cache & Security Guard)<br/><i>Checks: Was this asked before? Any harmful code injection?</i>"]
    
    %% Step 3: Supervisor
    BOSS["🧑‍💼 3. The Manager Robot (Supervisor)<br/><i>Breaks the request into 3 clear tasks for specialists</i>"]
    
    %% Step 4: Swarm
    subgraph TEAM["🤝 4. The 3 Specialist Robots"]
        direction TB
        RESEARCH["🔍 The Researcher (Hybrid RAG)<br/><i>Finds the official return rules (14-day window, 15% restocking fee)</i>"]
        ACCT["🧮 The Accountant (Tool Worker)<br/><i>Queries orders database ($3,499) and calculates net refund ($2,974.15)</i>"]
        AUDIT["⚖️ The Inspector (Compliance Worker)<br/><i>Verifies order dates and runtime hours against policy rules</i>"]
    end
    
    %% Step 5: Financial Safety Gate
    GATE{"🚨 5. Financial Safety Gate<br/>Is refund > $500?"}
    
    HUMAN["👨‍💼 Safe Route: Manager Review (HITL)<br/><i>Paused for human sign-off (Prevents unauthorized payout)</i>"]
    AUTO["⚡ Fast Route: Instant Auto-Approval<br/><i>Approved automatically (≤ $500)</i>"]
    
    %% Step 6: Stream Response
    STREAM["💬 6. Verified Customer Response<br/><i>FastAPI SSE streams verified answer word-by-word with rule citations</i>"]

    CUST --> FRONT
    FRONT --> BOSS
    BOSS --> RESEARCH
    BOSS --> ACCT
    BOSS --> AUDIT
    RESEARCH --> GATE
    ACCT --> GATE
    AUDIT --> GATE
    GATE -- "Yes (> $500)" --> HUMAN
    GATE -- "No (≤ $500)" --> AUTO
    HUMAN --> STREAM
    AUTO --> STREAM
```

---

## 📁 Repository Structure

```
agentic-ai-playbook/
├── 01_advanced_rag/                  # 🔍 RAG Foundations & Retrieval Engines
│   ├── chunking_strategies.py        # Text cleaning (removes ===/---) & section chunking
│   ├── hybrid_retriever.py           # BM25 + Dense Vectors with Reciprocal Rank Fusion (RRF)
│   ├── reranker.py                   # Proximity re-ranking & verifiable citation extraction
│   ├── llm_generator.py              # Sub-Pipeline 4: Grounded generation & verified citations
│   ├── rag_patterns.py               # 5 Extended Patterns: Query-Transform, CRAG, Self-RAG, Adaptive, GraphRAG
│   └── pipeline.py                   # Master integration pipeline (orchestrates sub-pipelines 1-4)
│
├── 02_agentic_patterns/              # 🤖 Core Agent Reasoning Loops & Safety
│   ├── tools.py                      # Order lookup, policy validation, refund calculation & HITL gate
│   ├── react_agent.py                # ReAct (Thought ➔ Action ➔ Observation) with loop-breaker (max_steps=5)
│   ├── plan_and_solve.py             # Plan-and-Execute decomposition & Reflexion self-critique
│   ├── mcp_server.py                 # MCP-style JSON-RPC 2.0 server (allowlist, read-only, idempotency_key)
│   └── pipeline.py                   # Master integration pipeline (single-call agent execution)
│
├── 03_multiagent_systems/            # 🐝 Multi-Agent Swarms & Deep Researcher
│   ├── retrieval_worker.py           # Worker 1 (Deep Researcher): Multi-query RAG search & verifiable citations
│   ├── tool_worker.py                # Worker 2 (Accountant): Orders DB lookup, calendar math & fee calculation
│   ├── compliance_worker.py          # Worker 3 (Auditor): Invariant checks & $500 HITL financial gate
│   ├── supervisor_agent.py           # Coordinator (Boss): Query decomposition, delegation & synthesis
│   ├── handoffs.py                   # Swarm mechanics: Dynamic agent-to-agent transitions & context passing
│   └── pipeline.py                   # Master integration pipeline (single-call swarm execution)
│
├── 04_memory_and_guardrails/         # 🛡️ Production Safety & State
│   ├── memory_manager.py             # Sliding-window message retention & rolling summary compression
│   ├── sql_guardrails.py             # sqlglot AST parsing (blocks DROP/DELETE) & LIMIT 50 default (max 100)
│   ├── schema_guardrail.py           # Output schema verification & PII redaction (CC, SSN, email)
│   └── pipeline.py                   # Master integration pipeline (single-call guarded execution)
│
├── 05_serving_and_evals/             # ⚡ Production Serving & LLM CI/CD
│   ├── semantic_cache.py             # Sub-5ms cosine similarity caching (cuts API costs 40%+)
│   ├── streaming_server.py           # FastAPI SSE token streaming (<300ms time-to-first-token)
│   ├── rag_triad_eval.py             # RAG Triad evals: Faithfulness, Relevance & Precision
│   ├── trajectory_eval.py            # AgentOps: tool trajectory, loop detection, idempotency & memory probes
│   └── pipeline.py                   # Master integration pipeline (unified serving & eval telemetry)
│
├── data/ecommerce/                   # 🛒 Real-world policies & customer orders database
│   ├── 2026_current_policy.txt       # Store return, warranty, and VIP policies
│   ├── orders_database.json          # Realistic multi-category customer orders
│   └── store_faq_kb.txt              # Customer service FAQ runbook
│
├── tests/                            # 🧪 Pytest verification suite (78 Passing — offline by default via conftest.py)
│   ├── conftest.py                   # Forces deterministic offline mode unless --live is passed
│   ├── test_rag.py                   # 16 tests verifying chunking, BM25, dense, RRF, citations & 5 extended RAG patterns
│   ├── test_agents.py                # 9 tests verifying tools, ReAct loop, HITL gate, plan & pipeline
│   ├── test_mcp_server.py            # 5 tests verifying MCP tools/list, allowlist, read-only & idempotency replay
│   ├── test_multiagent.py            # 13 tests verifying workers, deep research, handoffs & swarm pipeline
│   ├── test_memory_guardrails.py     # 15 tests verifying memory window, SQL AST blocks & PII masking
│   ├── test_serving_evals.py         # 10 tests verifying SSE stream, semantic cache & RAG Triad
│   ├── test_trajectory_eval.py       # 8 tests verifying tool trajectory, loops, idempotency & memory probes
│   └── test_setup.py                 # Smoke tests for package discovery
│
├── .github/workflows/ci.yml          # ⚙️ GitHub Actions automated testing (Py 3.10 - 3.12)
├── requirements.txt                  # Standard dependencies
└── .env.example                      # Configuration template
```

---

## ⚡ Quick Start

### 1. Clone & Setup Environment
```bash
git clone https://github.com/chanakyachandu/agentic-ai-playbook.git
cd agentic-ai-playbook

# Virtual environment setup
python -m venv .venv

# Windows:
.venv\Scripts\activate

# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure API Keys
Copy the environment template and insert your Gemini API key:
```bash
cp .env.example .env
```

### 3. Run Automated Tests
```bash
pytest tests/ -v
```

---

## 📋 Resume Highlights

> - **Production Multi-Agent Swarms**: Architected autonomous multi-agent pipelines with hierarchical Supervisor coordination, dynamic tool execution, and consensus-driven fact-checking.
> - **Enterprise RAG & Hybrid Retrieval**: Implemented hybrid search (BM25 + dense vectors via RRF, citation grounding) plus 5 modular patterns: Query-Transform, Corrective RAG (CRAG), Self-RAG, Adaptive routing, and lightweight GraphRAG.
> - **Defensive Guardrails & Memory**: Engineered AST-based SQL guardrails to block destructive queries and stateful sliding-window session memory for multi-turn conversations.
> - **High-Performance Serving & CI/CD**: Built streaming FastAPI endpoints with Server-Sent Events (SSE) and automated GitHub Actions CI testing across Python 3.10–3.12.

---

## 📄 License
This project is open-source under the [MIT License](LICENSE).

