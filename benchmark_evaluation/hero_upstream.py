"""Pinned HERO prebuilt grading functions, without training/runtime dependencies.

Source: XLearning-SCU/HERO, revision 9558bbe458e30fdb879ec92ba7ada04d1c75f212,
src/hero/trajectory/evaluator/swe_grading.py. The three function bodies below
are copied unchanged; native no-review grading calls this upstream implementation.
"""
from __future__ import annotations

import json
import re
from typing import Any

def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except Exception:
            value = [value] if value else []
    if isinstance(value, list):
        return [str(item) for item in value if str(item)]
    return [str(value)]

def _expected_status(log_text: str, names: list[str]) -> dict[str, str]:
    status: dict[str, str] = {}
    for name in (str(item).strip() for item in names):
        if not name:
            continue
        token = rf"(?<![A-Za-z0-9_./:-]){re.escape(name)}(?![A-Za-z0-9_./:-])"
        failed = (
            rf"--- FAIL: {token}(?:\s|$|\()",
            rf"test {token} \.\.\. FAILED",
            rf"\bFAIL(?:ED)?\b.*{token}",
            rf"{token}.*\bFAIL(?:ED)?\b",
        )
        passed = (
            rf"--- PASS: {token}(?:\s|$|\()",
            rf"test {token} \.\.\. ok",
            rf"\bPASS\b.*{token}",
            rf"{token}.*\bPASS(?:ED)?\b",
        )
        if any(re.search(pattern, log_text, re.MULTILINE) for pattern in failed):
            status[name] = "FAILED"
        elif any(re.search(pattern, log_text, re.MULTILINE) for pattern in passed):
            status[name] = "PASSED"
    return status

def prebuilt_report_from_log(
    instance: dict[str, Any], log_text: str, exit_code: int
) -> dict[str, Any]:
    """Match the combined golden evaluator's Multi-SWE/ReBench verdict."""

    f2p = _as_str_list(instance.get("FAIL_TO_PASS"))
    p2p = _as_str_list(instance.get("PASS_TO_PASS"))
    f2p_status = _expected_status(log_text, f2p)
    p2p_status = _expected_status(log_text, p2p)
    f2p_success = [name for name in f2p if f2p_status.get(name) == "PASSED"]
    f2p_failure = [name for name in f2p if f2p_status.get(name) != "PASSED"]
    p2p_success = [name for name in p2p if p2p_status.get(name) == "PASSED"]
    p2p_failure = [name for name in p2p if p2p_status.get(name) == "FAILED"]
    parsed_expected = bool(f2p_status or p2p_status)
    resolved = not f2p_failure and not p2p_failure if f2p else exit_code == 0
    if not parsed_expected:
        resolved = exit_code == 0
    return {
        "resolved": resolved,
        "tests_status": {
            "FAIL_TO_PASS": {"success": f2p_success, "failure": f2p_failure},
            "PASS_TO_PASS": {"success": p2p_success, "failure": p2p_failure},
        },
        "exit_code": exit_code,
        "parsed_expected_tests": parsed_expected,
    }
