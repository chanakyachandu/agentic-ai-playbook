"""
Pytest configuration for agentic-ai-playbook.
Forces deterministic offline mode by default so `pytest` finishes in <1s even
when a parent `.env` exposes a live GEMINI_API_KEY. Pass `--live` to opt into
real network calls.
"""

import os
import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--live",
        action="store_true",
        default=False,
        help="Allow tests to call live external LLM APIs using GEMINI_API_KEY.",
    )


def pytest_configure(config):
    if not config.getoption("--live"):
        os.environ["GEMINI_API_KEY"] = "your_gemini_api_key_here"
