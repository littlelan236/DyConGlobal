from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
import copy
import json
import math

import pytest
import yaml

from core.io import write_json
from RL.online_runtime import OnlineRow, SourceMass, online_row_masses


def _row(key, step, inputs, output, reward=1., reason=None):
    return OnlineRow(f"{key}-{step}", "task", "baseline", "task", tuple(inputs), tuple(output),
        (-1.,) * len(output), None, reward, trajectory_id=key, agent_step=step,
        resolved=reward > 0, reward_reason=reason)


def _dataset(path, trajectories, *, compressed=True):
    from RL.offline_baseline import _encode_rows
    from dataclasses import asdict
    (path / "trajectories").mkdir(parents=True)
    entries = []
    for key, rows in trajectories.items():
        total = sum(len(r.completion_token_ids) for r in rows)
        rows = [replace(r, trajectory_token_count=total) for r in rows]
        payload = _encode_rows(rows, total) if compressed else [asdict(r) for r in rows]
        write_json(path / "trajectories" / (key + ".json"), payload)
        entries.append({"id": key, "task": "task", "failure": rows[0].reward_reason,
                        "tokens": total, "raw_reward": rows[0].advantage,
                        "run": "run", "rollout": key, "trajectory_sha256": key,
                        "tokenizer": "tok", "model": "base"})
    write_json(path / "manifest.json", {"schema_version": 2 if compressed else 1,
                                       "probability": "raw_t1", "runs": {}, "entries": entries})


@pytest.mark.parametrize("compressed", [True, False])
def test_loop_view_masks_only_loop_steps_preserves_context_mass_and_source(tmp_path, compressed):
    from RL.baseline_views import prepare_view
    from RL.offline_baseline import BaselinePool, _task_grpo_rows, prepare_task_reward_stats
    from RL.online_trace import build_training_traces
    # The loop occurs after a normal prefix; a later non-loop step is also present.
    prefix = [1, 2, 3]
    looping = [*prefix, 4, 4, 4, 4]
    tail = [*looping, 5, 6]
    trajectories = {
        "loop": [_row("loop", 0, prefix, [2, 3]), _row("loop", 1, looping, [4]*4),
                 _row("loop", 2, tail, [5, 6])],
        "limit": [_row("limit", 0, [1, 2], [2], -3., "LimitsExceeded"),
                  _row("limit", 1, [1, 2, 3], [3], -3., "LimitsExceeded")],
        "normal": [_row("normal", 0, [1, 2, 3], [2, 3])],
    }
    source, output = tmp_path / "source", tmp_path / "view"
    _dataset(source, trajectories, compressed=compressed)
    cfg = {"source_dataset": str(source), "output": str(output), "loop_reward": -2.,
           "limits_exceeded_reward": -2., "workers": 1,
           "token_loop": {"min_generated_tokens": 4, "repeat_count": 2,
                          "max_period_tokens": 2, "min_repeated_tokens": 4,
                          "check_interval_tokens": 1}}
    config = tmp_path / "view.yaml"
    config.write_text(yaml.safe_dump(cfg))
    report = prepare_view(tmp_path, config)
    assert report["trajectories"] == 3 and report["discarded"] == []
    from RL.config import OfflineBaseline
    from RL.offline_baseline import binding
    settings = OfflineBaseline(dataset=str(output), advantage_mode="task_grpo")
    binding(settings, "base", "tok")
    with pytest.raises(ValueError, match="differs from sealed"):
        binding(settings.model_copy(update={"loop_reward": -3.}), "base", "tok")
    assert (output / "trajectories/loop.json").stat().st_ino == (source / "trajectories/loop.json").stat().st_ino
    rows, _, _ = BaselinePool(output, seed=0, n=1, m=8).batch({})
    loop = next(r for r in rows if r.trajectory_id == "loop")
    assert loop.input_token_ids == tuple(looping)
    assert loop.completion_token_ids == (4,)*4 and loop.agent_step == 1
    assert loop.advantage == -2. and loop.trajectory_token_count == 4
    assert len([r for r in rows if r.trajectory_id == "limit"]) == 2
    assert all(r.advantage == -2. for r in rows if r.trajectory_id == "limit")
    assert next(r for r in rows if r.trajectory_id == "normal").advantage == 1.
    masses = online_row_masses(rows, SourceMass(0, 1))
    for key in trajectories:
        assert sum(mass for r, mass in zip(rows, masses) if r.trajectory_id == key) == pytest.approx(1/3)
    traces, coefficients, _ = build_training_traces(rows, masses, max_input_tokens=None, max_completion_tokens=2)
    trace = next(r for r in traces if r.trajectory_id == "loop")
    assert trace.supervision_positions == (3, 4, 5, 6)
    stats = prepare_task_reward_stats(output)
    assert stats["tasks"]["task"]["histogram"] == [[-2., 2], [1., 1]]
    normalized, _ = _task_grpo_rows(rows, stats, normalize_std=False)
    assert [r.advantage for r in normalized if r.trajectory_id == "loop"] == [-1.]
    # Ordinary trajectories in the original immutable dataset retain old rewards.
    original, _, _ = BaselinePool(source, seed=0, n=1, m=8).batch({})
    assert len([r for r in original if r.trajectory_id == "loop"]) == 3
    assert all(r.advantage == -3. for r in original if r.trajectory_id == "limit")


def test_cross_step_marker_range_and_single_step_marker_are_distinct():
    from RL.baseline_views import marker_steps
    messages = [{"extra": {"response": {"id": str(i)}}} for i in range(6)]
    messages[4]["extra"]["loop_detection"] = {"start_step": 1, "end_step": 4}
    messages[0]["extra"]["response"]["dycon_reasoning_loop"] = {"rule": "exact_token_period_v1"}
    steps, kinds = marker_steps({"messages": messages})
    assert steps == [0, 1, 2, 3, 4]
    assert kinds == ["reasoning_action", "token_period"]
    messages[4]["extra"]["loop_detection"]["start_step"] = 0
    messages[4]["extra"]["loop_detection"]["end_step"] = 12
    with pytest.raises(ValueError, match="coverage"):
        marker_steps({"messages": messages})


@pytest.mark.parametrize("compressed", [True, False])
def test_full_completion_view_reuses_loop_labels_rewards_and_all_steps(tmp_path, monkeypatch, compressed):
    from RL.baseline_views import prepare_view
    from RL.offline_baseline import BaselinePool
    from RL.online_trace import build_training_traces
    source, loops, full = (tmp_path / name for name in ("source", "loops", "full"))
    trajectories = {
        "loop": [_row("loop", 0, [1, 2, 3], [2, 3]),
                 _row("loop", 1, [1, 2, 3, 4, 4, 4, 4], [4]*4),
                 _row("loop", 2, [1, 2, 3, 4, 4, 4, 4, 5, 6], [5, 6])],
        "normal": [_row("normal", 0, [1, 2, 3], [2, 3])],
    }
    _dataset(source, trajectories, compressed=compressed)
    config = tmp_path / "view.yaml"
    cfg = {"source_dataset": str(source), "output": str(loops), "workers": 1,
           "loop_reward": -2., "limits_exceeded_reward": -2.,
           "token_loop": {"min_generated_tokens": 4, "repeat_count": 2,
                          "max_period_tokens": 2, "min_repeated_tokens": 4,
                          "check_interval_tokens": 1}}
    config.write_text(yaml.safe_dump(cfg))
    prepare_view(tmp_path, config)
    old = json.loads((loops / "manifest.json").read_text())
    # Converting an existing sealed view must not scan any token shard.
    with monkeypatch.context() as patch:
        patch.setattr("RL.offline_baseline._read_shard",
                      lambda *_: pytest.fail("full-completion conversion read token data"))
        config.write_text(yaml.safe_dump({"source_dataset": str(loops), "output": str(full),
                                          "loop_supervision": "full_completion"}))
        report = prepare_view(tmp_path, config)
    new = json.loads((full / "manifest.json").read_text())
    assert report["supervised_tokens"] == 10
    for before, after in zip(old["entries"], new["entries"]):
        assert before["raw_reward"] == after["raw_reward"]
        assert before["failure"] == after["failure"]
        assert before["training_view"]["loop_kinds"] == after["training_view"]["loop_kinds"]
        assert after["training_view"]["supervised_agent_steps"] is None
        assert after["supervised_tokens"] == after["tokens"]
    assert new["entries"][0]["training_view"]["loop_agent_steps"] == [1]
    assert json.loads((loops / "task-reward-stats.json").read_text())["tasks"] == \
           json.loads((full / "task-reward-stats.json").read_text())["tasks"]
    assert (full / "trajectories/loop.json").stat().st_ino == (source / "trajectories/loop.json").stat().st_ino
    rows, _, _ = BaselinePool(full, seed=0, n=1, m=4).batch({})
    selected = sorted((r for r in rows if r.trajectory_id == "loop"), key=lambda r: r.agent_step)
    assert [r.agent_step for r in selected] == [0, 1, 2]
    assert all(r.advantage == -2. and r.trajectory_token_count == 8 for r in selected)
    masses = online_row_masses(rows, SourceMass(0, 1))
    assert sum(m for r, m in zip(rows, masses) if r.trajectory_id == "loop") == pytest.approx(.5)
    traces, _, _ = build_training_traces(rows, masses, max_input_tokens=None, max_completion_tokens=16)
    loop_traces = [r for r in traces if r.trajectory_id == "loop"]
    assert sum(len(r.completion_token_ids) for r in loop_traces) == 8
    assert len(loop_traces) == 1
    # Reward edits are outside this metadata-only conversion.
    config.write_text(yaml.safe_dump({"source_dataset": str(loops), "output": str(tmp_path / "bad"),
                                      "loop_supervision": "full_completion", "loop_reward": -3.}))
    with pytest.raises(ValueError, match="preserve sealed loop_reward"):
        prepare_view(tmp_path, config)


def test_std_switch_is_dataset_centering_and_changes_resume_binding(tmp_path):
    from RL.offline_baseline import _task_grpo_rows, prepare_task_reward_stats, binding, _active_task_ids
    from RL.config import OfflineBaseline
    trajectories = {str(i): [_row(str(i), 0, [1, 2], [2], reward,
                                "LimitsExceeded" if reward == -3. else None)]
                    for i, reward in enumerate([1., 1., -1., -3.])}
    _dataset(tmp_path / "data", trajectories)
    stats = prepare_task_reward_stats(tmp_path / "data")
    rows = [replace(v[0], trajectory_token_count=1) for v in trajectories.values()]
    old, _ = _task_grpo_rows(rows, stats)
    new, metrics = _task_grpo_rows(rows, stats, normalize_std=False)
    for a, b, raw in zip(old, new, rows):
        assert b.advantage == raw.advantage + .5
        assert a.advantage == pytest.approx(b.advantage / (math.sqrt(2.75) + 1e-8))
    assert metrics["advantage_scale_mode"] == "centered"
    settings = OfflineBaseline(dataset=str(tmp_path / "data"), advantage_mode="task_grpo")
    prior = binding(settings, "base", "tok")
    assert "task_grpo_normalize_std" not in prior["config"]
    changed = binding(settings.model_copy(update={"task_grpo_normalize_std": False}), "base", "tok")
    assert prior != changed and changed["config"]["task_grpo_normalize_std"] is False
    assert _active_task_ids({"tasks": {"zero": {"std": 0.}, "task": {"std": 2.}}}) == {"task"}


def test_loop_prefix_remains_differentiable_but_nonloop_tokens_have_no_direct_loss():
    import torch
    from RL.online_runtime import collate_rows, online_selected_logprobs
    from RL.online_trace import build_training_traces
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(8, 4)
            self.head = torch.nn.Linear(4, 8)
        def forward(self, input_ids, attention_mask):
            return NS(logits=self.head(self.embedding(input_ids).cumsum(1)))
    row = replace(_row("loop", 2, [1, 2, 3, 4, 5, 6], [5, 6], -2., "reasoning_loop"),
                  trajectory_token_count=2)
    traces, _, _ = build_training_traces([row], [1.], max_input_tokens=None)
    tensors = collate_rows(traces, device=torch.device("cpu"))
    assert tensors["loss_mask"].nonzero().tolist() == [[0, 4], [0, 5]]
    torch.manual_seed(4)
    model = Model()
    logp, mask = online_selected_logprobs(model, tensors)
    (-logp[mask].mean()).backward()
    assert model.embedding.weight.grad[1:4].abs().sum() > 0  # historical context receives gradients
    assert model.embedding.weight.grad[6].abs().sum() == 0  # final target not an autoregressive input


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
def test_length_lpt_is_deterministic_complete_and_reduces_skew(world_size):
    from RL.grpo.schedule import assign_units
    costs = [100., 1., 1., 1., 90., 1., 1., 1., 80., 1., 1., 1., 70., 1., 1., 1.]
    owners = assign_units(costs, world_size, algorithm="length_lpt_v1")
    assert owners == assign_units(costs, world_size, algorithm="length_lpt_v1")
    assert len(owners) == len(costs) and set(owners) == set(range(world_size))
    old = assign_units(costs, world_size)
    load = lambda placement: [sum(c for c, owner in zip(costs, placement) if owner == r) for r in range(world_size)]
    assert max(load(owners)) <= max(load(old))


def test_length_task_pool_has_no_duplicate_or_missing_tasks_and_resume(tmp_path):
    from RL.offline_baseline import BaselinePool
    entries = [{"id": str(i), "task": str(i), "tokens": 10 ** (i % 5)} for i in range(157)]
    write_json(tmp_path / "manifest.json", {"schema_version": 1, "probability": "raw_t1", "entries": entries})
    from RL.grpo.schedule import order_groups
    pool = BaselinePool(tmp_path, seed=7, n=2, m=4, task_schedule="prefix_length_pool128_v1")
    first = order_groups(sorted(pool.tasks), seed=7, batch_size=2, prompt_length=pool.task_costs.get)
    assert len(first) == len(set(first)) == 157
    assert set(first) == set(pool.tasks)
    assert first == order_groups(sorted(pool.tasks), seed=7, batch_size=2, prompt_length=pool.task_costs.get)


def _scheduled_rank(rank, store, dataset):
    import torch
    import torch.distributed as dist
    from RL.config import OfflineBaseline
    from RL.offline_baseline import binding, build_updater
    from RL.parallel import GroupParallel

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(8, 4)
            self.head = torch.nn.Linear(4, 8)
        def forward(self, input_ids, attention_mask):
            return NS(logits=self.head(self.embedding(input_ids).cumsum(1)))

    def compute(context, schedule):
        torch.manual_seed(12)
        model = Model()
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
        settings = OfflineBaseline(dataset=dataset, advantage_mode="task_grpo",
            task_grpo_normalize_std=False, dycon_weight=.8, baseline_weight=.2, kl_beta=0.,
            tasks_per_update=1, trajectories_per_task=4, trace_schedule=schedule,
            max_trace_input_tokens=None, max_trace_completion_tokens=2)
        contract = {"grpo": {"reference_identity": {"model_fingerprint": "base", "tokenizer_fingerprint": "tok"}},
                    "offline_baseline": binding(settings, "base", "tok")}
        updater = build_updater(NS(offline_baseline=settings, training=NS(), grpo=None),
                                model, dataset, contract, optimizer, scheduler)
        # Include existing DyCon gradients, as in mixed training.
        (.1 * model.embedding.weight.square().mean()).backward()
        if context and rank != 0:
            model.zero_grad(set_to_none=True)
        metrics, cursor, _ = updater({"global_step": 0}, context)
        if context:
            context.reduce_gradients(list(model.parameters()))
            loss = sum(context.gather(metrics["loss"]))
        else:
            loss = metrics["loss"]
        return [p.grad for p in model.parameters()], loss, cursor, metrics

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=Path(store).as_uri(), rank=rank, world_size=2)
    try:
        oracle = compute(None, "ordinal_mod_v1")
        for schedule in ("ordinal_mod_v1", "length_lpt_v1"):
            actual = compute(GroupParallel(rank, 2, data_group=dist.group.WORLD), schedule)
            assert actual[1] == pytest.approx(oracle[1], abs=1e-7, rel=2e-5)
            assert actual[2] == oracle[2]
            for got, want in zip(actual[0], oracle[0]):
                torch.testing.assert_close(got, want, rtol=2e-5, atol=1e-7)
            assert actual[3]["trace_schedule"]["version"] == schedule
            assert sum(actual[3]["trace_schedule"]["rank_unit_counts"]) == actual[3]["row_count"]
    finally:
        dist.destroy_process_group()


def test_real_two_rank_scheduling_preserves_mixed_gradient_and_centered_advantage(tmp_path):
    import torch.multiprocessing as mp
    from RL.offline_baseline import prepare_task_reward_stats
    trajectories = {
        "good": [_row("good", 0, [1, 2], [2])],
        "bad": [_row("bad", i, [1, *([3] * (i + 1))], [3], -2., "LimitsExceeded")
                for i in range(5)],
    }
    _dataset(tmp_path / "data", trajectories)
    prepare_task_reward_stats(tmp_path / "data")
    mp.spawn(_scheduled_rank, args=(str(tmp_path / "store"), str(tmp_path / "data")), nprocs=2, join=True)


@pytest.mark.parametrize("arguments", [
    ["rl-prepare-baseline-view", "--view-config", "view.yaml"],
    ["rl-prepare-baseline-loop-evidence", "--dataset", "dataset", "--output", "markers.json"],
])
def test_public_cli_routes_baseline_views_without_container_recovery(arguments, monkeypatch, capsys):
    import core.cli
    import RL.cli
    seen = []
    monkeypatch.setattr(core.cli, "resolve", lambda *_: {"project_root": "/workspace"})
    monkeypatch.setattr(RL.cli, "execute", lambda args, cfg: seen.append(args.command) or {"ok": True})
    core.cli.main(arguments)
    assert seen == [arguments[0]]
    assert json.loads(capsys.readouterr().out) == {"ok": True}
