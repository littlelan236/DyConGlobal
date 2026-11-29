"""Reconstruct tool prefixes from canonical mini-swe-agent history."""

import copy
import time
from dataclasses import asdict

from core.io import hash_json, write_json
from rollout.key_steps.state import ReplayMismatch, logical_cost


def observation(result):
    """Ignore timestamps and transport metadata in tool observations."""
    return {
        "output": result.get("raw_output", result.get("output", "")),
        "returncode": result.get("returncode"),
        "exception_info": result.get("exception_info", ""),
    }


def index(trajectory):
    """Index only observed executed actions; a candidate is never replayed early."""
    messages = trajectory.get("messages", [])
    boundaries, actions, seen = [], [], set()
    prefix_error = None
    calls = 0
    for mi, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        extra = message.get("extra") or {}
        summary = extra.get("dycon_parallel")
        if summary:
            step = summary["step_id"]
            if type(step) is not int or step < 0 or step in seen:
                raise ReplayMismatch("Invalid or duplicate historical step")
            seen.add(step)
            boundary = {
                "step": step, "message_index": mi, "action_count": len(actions), "n_calls": calls,
            }
            if prefix_error:
                boundary["unverifiable"] = prefix_error
            boundaries.append(boundary)
        calls += 1
        if extra.get("action_executed") is False:
            continue
        end = next((i for i in range(mi + 1, len(messages))
                    if messages[i].get("role") in {"assistant", "exit"}), len(messages))
        outputs = [m for m in messages[mi + 1:end] if m.get("role") == "tool"]
        for ai, action in enumerate(extra.get("actions", [])):
            tool_id = action.get("tool_call_id")
            matches = [m for m in outputs if tool_id and m.get("tool_call_id") == tool_id]
            # Older native histories can omit IDs, but never guess a partial batch.
            if not tool_id and len(outputs) == len(extra["actions"]):
                matches = [outputs[ai]]
            if len(matches) != 1 or "returncode" not in (matches[0].get("extra") or {}):
                prefix_error = "Historical action lacks an unambiguous recorded observation"
                break
            expected = observation(matches[0]["extra"])
            actions.append({
                "action": copy.deepcopy(action), "cwd": "", "timeout": None,
                "returncode": expected["returncode"], "exception_info": expected["exception_info"],
                "observation_sha256": hash_json(expected),
            })
    return boundaries, actions


def agent_state(agent, trajectory, boundary, template_vars=None):
    """Recover budget and loop counters from the actual historical prefix."""
    from rollout.agent import _step_fingerprint
    from rollout.loop_escape import LoopEscapeHistory

    messages = trajectory["messages"]
    history = messages[:boundary["message_index"]]
    loop, loop_step, errors = [], 0, 0
    escape = LoopEscapeHistory()
    for message in history:
        extra = message.get("extra") or {}
        if message.get("role") == "assistant":
            loop_step += 1
            loop.append(_step_fingerprint(message))
            errors = 0
            summary = extra.get("dycon_parallel") or {}
            if summary and all("loop_escape" in c and "output_available" in c["loop_escape"]
                               for c in summary.get("candidates", [])):
                escape.remember(summary)
        elif message.get("role") == "user" and extra.get("response"):
            errors += 1
            loop.clear()
    current_response = (messages[boundary["message_index"]].get("extra") or {}).get("response") or {}
    created = [((m.get("extra") or {}).get("response") or {}).get("created") for m in history]
    created = [v for v in created if type(v) in (int, float)]
    current = current_response.get("created")
    elapsed = max(0.0, current - min(created)) if created and type(current) in (int, float) else 0.0
    return {
        "n_calls": boundary["n_calls"] + sum(
            m.get("role") != "assistant" and bool((m.get("extra") or {}).get("response")) for m in history
        ),
        "cost": logical_cost(history), "format_errors": errors,
        "loop_history": loop[-agent._loop_history.maxlen:] if agent._loop_history.maxlen else [],
        "loop_step": loop_step, "loop_escape": asdict(escape), "elapsed_seconds": elapsed,
        "extra_template_vars": copy.deepcopy(template_vars or {}),
    }


def replay(env, trajectory, target, receipt):
    """Replay historical tools without filesystem probes or exact output gates."""
    boundaries, actions = index(trajectory)
    boundary = next((b for b in boundaries if b["step"] == target), None)
    if boundary is None or boundary.get("unverifiable"):
        raise ReplayMismatch("Historical target has no executable prefix")
    started = time.monotonic()
    changed = []
    executed = 0
    try:
        for item in actions[:boundary["action_count"]]:
            actual = observation(env.execute(item["action"], item["cwd"], timeout=item["timeout"]))
            if actual["exception_info"] or actual["returncode"] in {124, 137}:
                raise ReplayMismatch("Replay action interrupted at " + str(executed))
            if actual["returncode"] != item["returncode"]:
                raise ReplayMismatch("Replay action return code differs at " + str(executed))
            if hash_json(actual) != item["observation_sha256"]:
                changed.append(executed)
            executed += 1
    except Exception as exc:
        write_json(receipt, {"schema_version": 1, "passed": False, "step": target,
                            "actions": executed, "reason": str(exc)[:1000]})
        if isinstance(exc, ReplayMismatch):
            raise
        raise ReplayMismatch("Historical replay failed: " + str(exc)[:1000]) from exc
    write_json(receipt, {"schema_version": 1, "passed": True, "step": target,
                        "actions": executed, "observation_changes": changed,
                        "elapsed_seconds": time.monotonic() - started})
    return boundary
