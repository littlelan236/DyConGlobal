"""Strict, run-local inputs for source collection and pure-replay continuations."""

import copy
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.io import hash_json, read_json


class KeyStepConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[1] = 1
    mode: Literal["source", "scan", "continuation"]
    branch_count: int = Field(default=8, ge=2, le=128)
    continuation_branches: int = Field(default=5, ge=1, le=128)
    branch_sample_seed: int = 20261125
    record_entropy: bool = True
    replay_mode: Literal["strict", "relaxed"] = "strict"
    backend: Literal["initial_replay_v1"] = "initial_replay_v1"
    state_roots: list[str] = Field(default_factory=lambda: ["/testbed", "/tmp"])
    small_file_bytes: int = Field(default=1048576, gt=0, le=1048576)
    max_state_paths: int = Field(default=30000, gt=0)
    inventory: dict | None = None
    schedule_seed: int = 20261124
    service_interval_seconds: float = Field(default=5.0, ge=0, allow_inf_nan=False)
    retry_backoff_seconds: float = Field(default=30.0, ge=0, allow_inf_nan=False)
    # A service applies to the entire task, including an unpredictable suffix.
    task_services: dict[str, list[str]] = Field(default_factory=dict)
    # Unknown external users share one conservative bucket by default.
    network_default: Literal["unknown-external", "local-only"] = "unknown-external"

    @model_validator(mode="after")
    def valid(self):
        if self.continuation_branches > self.branch_count:
            raise ValueError("continuation_branches cannot exceed the original branch_count")
        if self.mode == "source" and self.branch_count != 8:
            raise ValueError("New source collection uses B=8; historical continuations retain their original count")
        if self.replay_mode == "strict" and self.branch_count != 8:
            raise ValueError("Strict replay requires a recorded B=8 source")
        if self.replay_mode == "relaxed" and self.record_entropy:
            raise ValueError("Historical relaxed replay selects adaptive/random without generation entropy")
        if self.state_roots != ["/testbed", "/tmp"]:
            raise ValueError("v1 state coverage is explicitly /testbed and /tmp")
        if (self.mode in {"scan", "continuation"}) != (self.inventory is not None):
            raise ValueError("Scan and continuation modes require an inventory")
        return self


def prepare(cfg, path, *, from_run=None):
    """Called by run create BEFORE snapshot/plan hashes are published."""
    from core.config import UniqueLoader

    raw = yaml.load(Path(path).read_text(encoding="utf8"), Loader=UniqueLoader)
    raw = dict(raw)
    inventory_path = raw.get("inventory")
    if isinstance(inventory_path, str):
        inventory_path = (Path(path).resolve().parent / inventory_path).resolve()
        raw["inventory"] = read_json(inventory_path)
    options = KeyStepConfig.model_validate(raw).model_dump()
    result = copy.deepcopy(cfg)
    if options["replay_mode"] == "relaxed" and options["mode"] == "continuation":
        source_cfg = options["inventory"].get("source_config")
        if not isinstance(source_cfg, dict):
            raise ValueError("Relaxed historical continuation needs its frozen source config")
        result = copy.deepcopy(source_cfg)
        for key in ("project_root", "paths", "serving", "model"):
            result[key] = copy.deepcopy(cfg[key])
        result["config_source"] = cfg["config_source"]
        result["config_source_sha256"] = cfg["config_source_sha256"]
        for key in ("run_id", "operation", "selection", "selection_sha256", "clone_receipt"):
            result.pop(key, None)
        result["environment"] = {**result["environment"], **{
            key: cfg["environment"][key]
            for key in ("docker_host", "docker_executable", "docker_data_root", "wheelhouse")
            if key in cfg["environment"]
        }}
        result["environment"]["variables"] = copy.deepcopy(cfg["environment"]["variables"])
        result["paths"]["nas_root"] = cfg["paths"]["nas_root"]
        result["paths"]["artifact_roots"] = copy.deepcopy(cfg["paths"].get("artifact_roots", {}))
        result["paths"]["artifact_scan_roots"] = copy.deepcopy(cfg["paths"].get("artifact_scan_roots", []))
    if (
        result["benchmark"].get("backend", "swebench") != "swebench"
        or result["agent"].get("backend", "minisweagent") != "minisweagent"
    ):
        raise ValueError("Key-step v1 requires SWE-bench / mini-swe-agent")
    if result["serving"]["management"] != "managed" or result["serving"]["tensor_parallel_size"] != 1:
        raise ValueError("Generation entropy v1 requires managed TP=1")
    if result["steering"]["enabled"]:
        raise ValueError("Key-step v1 currently requires unsteered generation")
    if type(result["generation"].get("seed")) is not int:
        raise ValueError("Key-step entropy requires an explicit sampler seed")
    result["capture"]["enabled"] = True
    result["capture"].setdefault("logprobs", {})["enabled"] = True
    if not result["capture"].get("export", {}).get("enabled"):
        raise ValueError("Key-step collection requires persisted native token publication")
    result["execution"].setdefault("limits_retry", {})["enabled"] = False
    if options["mode"] == "source":
        if not result["parallel"].get("enabled") or not result["parallel"].get("estimator_ref"):
            raise ValueError("Source collection requires an existing estimator configuration")
        result["parallel"].update(
            branch_count=8, mode="parallel_consensus", policy="every_step", fallback_policy="stop"
        )
        result["parallel"].pop("entropy", None)
        result["parallel"]["consensus"] = result["parallel"].get("consensus") or {
            "rule": "exact_action",
            "tie_policy": "estimator_score",
            "retention_ratio": 0.5,
            "min_retained_branches": 2,
        }
    else:
        inv = options["inventory"]
        expected_schema = "key-step-scan-v1" if options["mode"] == "scan" else "key-step-inventory-v1"
        original_count = inv.get("source_branch_count", inv.get("branch_count"))
        if inv.get("schema") != expected_schema or original_count != options["branch_count"]:
            raise ValueError("Expected a sealed inventory with the original branch count")
        if options["mode"] == "continuation" and inv.get("continuation_branches") != options["continuation_branches"]:
            raise ValueError("Inventory and continuation_branches differ")
        if inv.get("replay_mode", "strict") != options["replay_mode"]:
            raise ValueError("Inventory and configuration replay modes differ")
        digest = inv.get("sha256")
        if digest != hash_json({k: v for k, v in inv.items() if k != "sha256"}):
            raise ValueError("Inventory hash mismatch")
        if options["replay_mode"] != "relaxed" and (not from_run or inv["source_run"] != from_run):
            raise ValueError("Continuation run requires --from-run matching its inventory")
        if options["replay_mode"] != "relaxed" and inv["source_config_hash"] != cfg.get("config_hash"):
            # Clone overrides rehash cfg. The immutable source is authoritative.
            from core.config import load_snapshot

            if inv["source_config_hash"] != load_snapshot(cfg["project_root"], from_run)["config_hash"]:
                raise ValueError("Inventory source configuration changed")
        result["parallel"].update(enabled=False, branch_count=1, mode="parallel")
        if options["mode"] == "scan":
            result["capture"]["enabled"] = False
            result["capture"]["logprobs"]["enabled"] = False
        result["parallel"].pop("entropy", None)
    # The original clone receipt still records its source policy. This new mode
    # has a distinct input surface, validated below and bound by config_hash.
    result.pop("parallel_policy", None)
    result["key_steps"] = options
    result["config_hash"] = hash_json(
        {k: v for k, v in result.items() if k not in {"config_hash", "selection", "selection_sha256"}}
    )
    from core.parallel_policy import validate_effective_parallel

    validate_effective_parallel(result)
    result["config_hash"] = hash_json(
        {k: v for k, v in result.items() if k not in {"config_hash", "selection", "selection_sha256"}}
    )
    return result


def work_items(cfg, selection, run_id, repeat_count, *, extension=None):
    from rollout.sampling import make_work_items

    settings = cfg.get("key_steps") or {}
    if settings.get("mode") not in {"scan", "continuation"}:
        return make_work_items(
            selection,
            run_id,
            repeat_count,
            cfg["generation"]["seed"],
            cfg.get("parallel", {}).get("branch_count", 1),
            extension=extension,
        )
    if extension:
        raise ValueError("Continuation inventory fixes all logical members; repetitions cannot be appended")
    inv = settings["inventory"]
    result = {
        "schema_version": 1,
        "run_id": run_id,
        "repeat_count": repeat_count,
        "selection_sha256": hash_json(selection),
        "seed_policy": {"name": "continuation_identity_v1", "base_seed": 0, "branch_stride": 1},
        "items": [],
    }
    for index, child in enumerate(inv["children"]):
        task_key = child["task_key"]
        task = selection["tasks"].get(task_key)
        if task is None or task["instance_id"] != child["instance_id"]:
            match = next(((key, value) for key, value in selection["tasks"].items()
                          if value["instance_id"] == child["instance_id"]), None)
            if match is not None:
                task_key, task = match
        if task is None or task["instance_id"] != child["instance_id"]:
            raise ValueError("Continuation task is outside frozen selection")
        result["items"].append(
            {
                "run_id": run_id,
                "task_key": task_key,
                "instance_id": child["instance_id"],
                "repetition_id": f"rep-{index:06d}",
                "repetition_index": index,
                "sample_key": "s-" + hash_json([run_id, child["child_id"]])[:32],
                "sample_seed": child["seed"],
                "seed_policy": "continuation_identity_v1",
                "continuation": child,
            }
        )
    if not result["items"]:
        raise ValueError("Inventory has no selected children")
    return result
