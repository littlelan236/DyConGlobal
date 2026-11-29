import random

from rollout.key_steps.history import index, replay
from rollout.key_steps.config import KeyStepConfig


def assistant(step, command, call_id):
    return {
        "role": "assistant",
        "extra": {
            "dycon_parallel": {"step_id": step},
            "actions": [{"command": command, "tool_call_id": call_id}],
        },
    }


def test_historical_prefix_indexes_only_observed_tools_and_allows_changed_outputs(tmp_path):
    trajectory = {"messages": [
        {"role": "system"}, {"role": "user"},
        assistant(0, "first", "c0"),
        {"role": "tool", "tool_call_id": "c0", "extra": {"raw_output": "old", "returncode": 0}},
        assistant(1, "second", "c1"),
        {"role": "tool", "tool_call_id": "c1", "extra": {"raw_output": "later", "returncode": 0}},
    ]}
    boundaries, actions = index(trajectory)
    assert [(x["step"], x["action_count"]) for x in boundaries] == [(0, 0), (1, 1)]
    assert [x["action"]["command"] for x in actions] == ["first", "second"]

    class Env:
        def __init__(self): self.calls = []
        def execute(self, action, cwd, timeout=None):
            self.calls.append(action["command"])
            return {"output": "changed", "returncode": 0, "exception_info": ""}

    env = Env()
    boundary = replay(env, trajectory, 1, tmp_path / "receipt.json")
    assert env.calls == ["first"]
    assert boundary["step"] == 1


def test_relaxed_historical_config_separates_source_and_continuation_counts():
    cfg = KeyStepConfig(
        mode="continuation", branch_count=32, continuation_branches=5,
        record_entropy=False, replay_mode="relaxed", inventory={"schema": "key-step-inventory-v1"},
    )
    assert cfg.branch_count == 32 and cfg.continuation_branches == 5


def test_branch_sample_is_fixed_without_replacement():
    first = sorted(random.Random(91).sample(range(32), 5))
    second = sorted(random.Random(91).sample(range(32), 5))
    assert first == second
    assert len(first) == len(set(first)) == 5
