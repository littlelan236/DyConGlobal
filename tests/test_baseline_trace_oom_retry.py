from types import SimpleNamespace as NS

import pytest
import torch

from RL.gradient_attribution import GradientAttribution
from RL.online_bootstrap import SourceMass
from RL.online_runtime import OnlineRolloutBatch, OnlineRow, TorchOnlineUpdater


def _batch():
    rows = tuple(OnlineRow(
        row_id=name, task_id="task", source="baseline", group_id="task",
        input_token_ids=(1, 2), completion_token_ids=(2,), rollout_logprobs=(0.0,),
        kl_reference_logprobs=None, advantage=1.0, trajectory_id=name)
        for name in ("first", "long"))
    return OnlineRolloutBatch(1, ("task",), "S0", "E0", rows)


class _Memory:
    max_retries = 1
    max_trace_retries = 1

    def __init__(self):
        self.retries = []
        self.events = []
        self.context = {"global_step": 0, "inflight_step": 1}
        self.logger = self

    def retry(self, batch, *, global_step, attempt_id):
        self.retries.append((global_step, attempt_id))

    def oom(self, error, *, phase):
        self.events.append(("oom", phase, error))

    def write(self, **event):
        self.events.append(event)


def _updater(model, memory):
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
    return TorchOnlineUpdater(model, NS(grad_clip=1., memory=NS(loss_chunk_tokens=16)),
        source_mass=SourceMass(0., 1.), optimizer_pair=(optimizer, scheduler),
        memory_controller=memory)


def test_only_oom_trace_retries_and_prior_gradients_survive_cpu_staging(monkeypatch):
    import RL.online_runtime as runtime

    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(1.)
    model.weight.grad = torch.tensor([[10.]])  # previously accumulated DyCon gradient
    memory = _Memory()
    updater = _updater(model, memory)
    calls = []

    def backward(updater, row, coefficient, attribution, ordinal, attempt):
        random_value = torch.rand(())
        calls.append((row.row_id, attempt, float(random_value)))
        amount = 1. if row.row_id == "first" else (100. if attempt == 0 else 2.)
        (updater.model.weight * amount).sum().backward()
        if row.row_id == "long" and attempt == 0:
            return {"state": "CUDA_OOM", "error": "injected OOM", "error_type": "OutOfMemoryError"}
        return {"state": "OK", "loss": amount, "source_losses": {"baseline": amount},
                "source_k3": {"baseline": 0.}, "ratio_mean": 0., "token_count": 1}

    monkeypatch.setattr(runtime, "_online_trace_backward", backward)
    rows, metrics, _ = updater.accumulate(_batch(), [1., 1.], SourceMass(0., 1.), 0,
                                         attribution=None)

    assert [row.row_id for row in rows] == ["first", "long"]
    assert [(name, attempt) for name, attempt, _ in calls] == [
        ("first", 0), ("long", 0), ("long", 1)]
    assert calls[1][2] == calls[2][2]  # same trace RNG after rollback
    assert torch.equal(model.weight.grad, torch.tensor([[13.]]))
    assert memory.retries == [(0, 1)]
    assert metrics["trace_oom_retries"] == 1
    assert metrics["skipped_oom_traces"] == []


def test_failed_trace_attribution_is_discarded(monkeypatch):
    import RL.online_runtime as runtime

    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(1.)
    memory = _Memory()
    updater = _updater(model, memory)
    attribution = GradientAttribution([model.weight])
    attribution._add("dycon", 0, torch.tensor([[3.]]))
    calls = []

    def backward(updater, row, coefficient, attribution, ordinal, attempt):
        value = 5. if attempt == 0 else 2.
        (updater.model.weight * value).sum().backward()
        attribution._add("baseline", 0, torch.tensor([[value]]))
        calls.append(attempt)
        if attempt == 0:
            return {"state": "CUDA_OOM", "error": "injected OOM", "error_type": "OutOfMemoryError"}
        return {"state": "OK", "loss": value, "source_losses": {"baseline": value},
                "source_k3": {"baseline": 0.}, "ratio_mean": 0., "token_count": 1}

    monkeypatch.setattr(runtime, "_online_trace_backward", backward)
    batch = OnlineRolloutBatch(1, ("task",), "S0", "E0", _batch().rows[:1])
    updater.accumulate(batch, [1.], SourceMass(0., 1.), 0, attribution=attribution)

    assert calls == [0, 1]
    assert torch.equal(attribution.buffers["dycon"][0], torch.tensor([[3.]]))
    assert torch.equal(attribution.buffers["baseline"][0], torch.tensor([[2.]]))


def test_retry_exhaustion_skips_trace_and_continues_without_renormalizing(monkeypatch):
    import RL.online_runtime as runtime

    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(1.)
    model.weight.grad = torch.tensor([[7.]])
    memory = _Memory()
    updater = _updater(model, memory)
    calls = []

    def backward(updater, row, coefficient, attribution, ordinal, attempt):
        calls.append((row.row_id, attempt))
        if row.row_id == "first":
            (updater.model.weight * 99.).sum().backward()
            return {"state": "CUDA_OOM", "error": "still OOM", "error_type": "OutOfMemoryError"}
        (updater.model.weight * 2.).sum().backward()
        return {"state": "OK", "loss": 2., "source_losses": {"baseline": 2.},
                "source_k3": {"baseline": 0.}, "ratio_mean": 0., "token_count": 1}

    monkeypatch.setattr(runtime, "_online_trace_backward", backward)
    batch = _batch()
    rows, metrics, _ = updater.accumulate(batch, [1., 1.], SourceMass(0., 1.), 0,
                                         attribution=None)
    assert [row.row_id for row in rows] == ["first", "long"]
    assert calls == [("first", 0), ("first", 1), ("long", 0)]
    assert torch.equal(model.weight.grad, torch.tensor([[9.]]))  # prior 7 + surviving trace 2
    assert memory.retries == [(0, 1)]
    assert metrics["trace_oom_retries"] == 1
    assert metrics["skipped_oom_traces"] == [{
        "online_row": 0, "task_id": "task", "trajectory_id": "first",
        "input_tokens": 2, "completion_tokens": 1, "retry_count": 1,
        "attempt_count": 2, "error": "still OOM"}]
    assert any(event.get("event") == "trace_skipped_after_oom_retries"
               for event in memory.events if isinstance(event, dict))


@pytest.mark.parametrize("error,expected", [
    (torch.OutOfMemoryError("CUDA allocation failed"), True),
    (RuntimeError("Triton Error [CUDA]: out of memory"), True),
    (RuntimeError("Triton Error [CUDA]: out of memory\noperator details"), True),
    (RuntimeError("Triton Error [CUDA]: an illegal memory access was encountered"), False),
    (RuntimeError("Triton Error [CUDA]: device-side assert triggered"), False),
    (RuntimeError("CPU allocator: out of memory"), False),
    (MemoryError("out of memory"), False),
    (ValueError("Triton Error [CUDA]: out of memory"), False),
    (RuntimeError("operation failed"), False),
])
def test_cuda_oom_classification(error, expected):
    from RL.memory import is_cuda_oom
    assert is_cuda_oom(error) is expected


@pytest.mark.parametrize("exhaust", [False, True])
def test_triton_oom_uses_real_trace_classifier_and_recovers(monkeypatch, exhaust):
    import RL.online_runtime as runtime

    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(1.)
    model.weight.grad = torch.tensor([[7.]])
    memory = _Memory()
    updater = _updater(model, memory)
    original_backward = runtime._online_trace_backward
    calls = []

    def collate_failure(*args, **kwargs):
        # Simulate work done before the Triton allocation failure.
        (model.weight * 99.).sum().backward()
        raise RuntimeError("Triton Error [CUDA]: out of memory")

    def backward(updater, row, coefficient, attribution, ordinal, attempt):
        calls.append((row.row_id, attempt))
        if row.row_id == "first" and (exhaust or attempt == 0):
            return original_backward(updater, row, coefficient, attribution, ordinal, attempt)
        (model.weight * coefficient * 2.).sum().backward()
        return {"state": "OK", "loss": 2., "source_losses": {"baseline": 2.},
                "source_k3": {"baseline": 0.}, "ratio_mean": 0., "token_count": 1}

    monkeypatch.setattr(runtime, "collate_rows", collate_failure)
    monkeypatch.setattr(runtime, "_online_trace_backward", backward)
    _, metrics, _ = updater.accumulate(_batch(), [.5, .25], SourceMass(0., 1.), 0,
                                       attribution=None)
    assert calls == [("first", 0), ("first", 1), ("long", 0)]
    assert memory.retries == [(0, 1)]
    assert metrics["trace_oom_retries"] == 1
    assert len(metrics["skipped_oom_traces"]) == int(exhaust)
    # Partial failed gradients are discarded; surviving trace weights are intact.
    torch.testing.assert_close(model.weight.grad, torch.tensor([[7.5 if exhaust else 8.5]]))



def test_zero_trace_retries_discards_partial_gradient_without_disabling_step_retries(monkeypatch):
    import RL.online_runtime as runtime

    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(1.)
    model.weight.grad = torch.tensor([[7.]])
    memory = _Memory()
    memory.max_trace_retries = 0
    updater = _updater(model, memory)
    calls = []

    def backward(updater, row, coefficient, attribution, ordinal, attempt):
        calls.append((row.row_id, attempt))
        if row.row_id == "first":
            (updater.model.weight * coefficient * 99.).sum().backward()
            return {"state": "CUDA_OOM", "error": "Triton Error [CUDA]: out of memory",
                    "error_type": "RuntimeError"}
        (updater.model.weight * coefficient * 2.).sum().backward()
        return {"state": "OK", "loss": 2., "source_losses": {"baseline": 2.},
                "source_k3": {"baseline": 0.}, "ratio_mean": 0., "token_count": 1}

    monkeypatch.setattr(runtime, "_online_trace_backward", backward)
    _, metrics, _ = updater.accumulate(_batch(), [.5, .25], SourceMass(0., 1.), 0,
                                       attribution=None)
    assert calls == [("first", 0), ("long", 0)]
    assert memory.max_retries == 1  # whole-update retry policy remains independent
    assert memory.retries == []
    assert metrics["trace_oom_retries"] == 0
    assert metrics["skipped_oom_traces"] == [{
        "online_row": 0, "task_id": "task", "trajectory_id": "first",
        "input_tokens": 2, "completion_tokens": 1, "retry_count": 0,
        "attempt_count": 1, "error": "Triton Error [CUDA]: out of memory"}]
    torch.testing.assert_close(model.weight.grad, torch.tensor([[7.5]]))
