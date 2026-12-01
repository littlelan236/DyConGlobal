"""Recovery must replay one whole mixed update without committing failed work."""
import json
from types import SimpleNamespace as NS

import pytest
import torch

from RL.config import Training
from RL.grpo.objective import ObjectiveResult
from RL.memory import MemoryController
from RL.training import train_grpo


def controller(tmp_path, mode="checkpoint_boundary", enabled=True):
    settings = Training(max_updates=1, gradient_accumulation_steps=1, learning_rate=.1,
        weight_decay=0, grad_clip=100, scheduler="constant", checkpoint_every_updates=1,
        memory={"activation_offload": mode, "auto_offload": {"prompt_tokens_threshold": 1},
                "oom_retry": {"enabled": enabled, "max_retries": 1}})
    offloader = NS(live_bytes=0, begin_window=lambda: None, set_enabled=lambda enabled: None)
    return MemoryController(NS(training=settings, run=NS(attempt_id="mixed-retry")),
                            tmp_path, offloader=offloader)


@pytest.mark.parametrize("mode", ["checkpoint_boundary", "auto"])
@pytest.mark.parametrize("local_failure", [True, False])
def test_mixed_boundary_oom_replays_gradients_rng_buffers_and_cursor(tmp_path, mode, local_failure):
    memory = controller(tmp_path, mode)
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(1.)
    model.register_buffer("marker", torch.zeros(1))
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, .9)
    group = NS(group_id="dycon", group_size=1, prompt_token_ids=[(1, 2)],
               completion_token_ids=[(3,)], loss_mask=torch.ones(1, 1, dtype=torch.bool))
    calls, updates, controls = [], [], []

    class Objective:
        def iter_results(self, model, group):
            assert model.marker.item() == 0
            model.marker.add_(1)
            loss = model.weight.square().sum()
            yield ObjectiveResult(loss, loss, loss * 0, {})

    class Peer:
        rank, world_size = 0, 2

        def control_step(self, step, attempt, phase, payload):
            controls.append((attempt, phase))
            if phase == "compute_result" and attempt == 0:
                if local_failure:
                    assert payload["state"] == "CUDA_OOM"
                    assert model.weight.grad is None  # cleanup precedes peer wait
                    assert model.marker.item() == 0
                    return [payload, {"state": "OK"}]
                return [payload, {"state": "CUDA_OOM", "rank": 1, "error": "peer OOM"}]
            return [payload]

        def finish_window(self, model, parameters, window, rows, loss, prefixes, seconds):
            return [row for _, row in rows], loss, prefixes, None

        def gather(self, payload):
            return [payload]

        def after_step(self, model):
            pass

    initial_cursor = {"cycle": 0, "offset": 60}
    state = {"global_step": 0, "group_cursor": 0, "consumed_groups": 0,
             "consumed_branches": 0, "consumed_tokens": 0, "baseline_cursor": initial_cursor}

    def baseline(before, parallel, *, replay_kl, oom_replay):
        assert before["baseline_cursor"] == initial_cursor
        assert model.marker.item() == 1
        assert model.weight.grad.item() == 2
        value = torch.rand(())
        calls.append((oom_replay, value))
        memory.phase("online_row_backward", online_row=47, task_id="failed-task",
                     trajectory_id="long", input_tokens=233353, completion_tokens=81920)
        model.weight.grad.mul_(.5)
        (model.weight * (2 if oom_replay else 11)).sum().backward()
        if local_failure and not oom_replay:
            raise torch.cuda.OutOfMemoryError("injected attention workspace")
        return {"loss": 0., "token_count": 1, "dycon_weight": .5,
                "source_compute_seconds": {"baseline": 0.}, "trace_oom_retries": 2,
                "skipped_oom_traces": [{"task_id": "skipped", "retry_count": 1}]}, \
            {"cycle": 0, "offset": 62}, None

    baseline.replay_kl = False
    baseline.attribution_every = 0
    result = train_grpo(model, [group], Objective(), optimizer, scheduler,
        group_batch_size=1, state=state, grad_clip=100, parallel=Peer(), memory_controller=memory,
        baseline=baseline, on_update=lambda state, metrics: updates.append(metrics))
    assert [retry for retry, _ in calls] == [False, True]
    assert torch.equal(calls[0][1], calls[1][1])
    torch.testing.assert_close(model.weight, torch.tensor([[.7]]))
    torch.testing.assert_close(optimizer.state[model.weight]["momentum_buffer"], torch.tensor([[3.]]))
    assert model.marker.item() == 1 and scheduler.last_epoch == 1
    assert result["global_step"] == result["consumed_groups"] == 1
    assert result["baseline_cursor"] == {"cycle": 0, "offset": 62}
    assert len(updates) == 1 and updates[0]["step_attempt"] == 1
    assert updates[0]["offline_baseline"]["trace_oom_retries"] == 2
    assert updates[0]["offline_baseline"]["skipped_oom_traces"] == [
        {"task_id": "skipped", "retry_count": 1, "rank": 0}]
    assert updates[0]["offload_decision"]["attention"] == "chunked_causal_sdpa_for_long_traces"
    assert (0, "cleanup") in controls and (1, "compute_result") in controls
    events = [json.loads(line) for line in (tmp_path / "memory-events.jsonl").read_text().splitlines()]
    if local_failure:
        failure = next(e for e in events if e["event"] == "attempt_result")["rank_results"][0]
        assert failure["trace"]["input_tokens"] == 233353
        assert "injected attention workspace" in failure["traceback"]
    assert any(e["event"] == "retry_start" for e in events)


def test_disabled_retry_remains_disabled_with_boundary_offload(tmp_path):
    assert controller(tmp_path, enabled=False).retry_limit({"mode": "checkpoint_boundary"}) == 0


def test_aggregated_phase_identifies_latest_trace(tmp_path):
    memory = controller(tmp_path)
    memory.begin_attempt((), global_step=30, attempt_id=0)
    memory.phase("online_row_backward", group_ordinal=123, online_row=7, input_tokens=23816)
    memory.phase("online_row_start", online_row=47, input_tokens=233353)
    memory.phase("online_row_backward")
    memory.pause()
    memory.flush_phases()
    events = [json.loads(line) for line in (tmp_path / "memory-events.jsonl").read_text().splitlines()]
    row = next(e for e in events if e.get("phase") == "online_row_backward")
    assert row["samples"] == 2
    assert row["online_row"] == 47 and row["input_tokens"] == 233353


def test_oom_event_merges_trace_fields_over_memory_sample(tmp_path):
    memory = controller(tmp_path)
    memory.context = {"global_step": 30, "inflight_step": 31}
    memory.fields = {"cgroup_remaining_bytes": None, "task_id": "failed-task",
                     "input_tokens": 233353, "completion_tokens": 81920}
    memory.oom("injected attention OOM", phase="offline_baseline")
    event = json.loads((tmp_path / "memory-events.jsonl").read_text())
    assert event["event"] == "oom" and event["global_step"] == 30
    assert event["task_id"] == "failed-task" and event["input_tokens"] == 233353
    assert "injected attention OOM" in event["error"]
