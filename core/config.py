"""One editable config; no implicit overlay or second split definition."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from core.io import artifact_roots, hash_json, identifier, read_json, sha256, write_json
from difficulty.probe_config import RidgeProbe


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Environment(Strict):
    docker_host: str
    docker_executable: str
    docker_data_root: str | None = None

    @model_validator(mode="after")
    def validate_docker_data_root(self):
        if self.docker_data_root is not None:
            path = Path(self.docker_data_root)
            if not path.is_absolute() or path == Path("/") or ".." in path.parts:
                raise ValueError("environment.docker_data_root must be an absolute non-root path")
        return self
    wheelhouse: str | None
    cwd: str
    user: str
    platform: str
    locale: str
    constraints: list[str]
    repo_pins: dict[str, list[str]]
    variables: dict[str, str]
    network_fallback: bool
    network_mode: str = "none"
    requirements_cache: str


class Sandbox(Strict):
    """Optional global task-container resource defaults."""
    memory_mb: int | None = Field(default=None, gt=0)


class Model(Strict):
    path: str | None
    fingerprint: str | None
    served_name: str | None
    trust_remote_code: bool
    verify_identity: bool = True


class ServingLoRA(Strict):
    adapter: str
    identity_sha256: str
    rank: int = Field(gt=0)


class Serving(Strict):
    lora: ServingLoRA | None = None
    base_url: str
    api_key_env: str
    management: Literal["external", "managed"]
    python: str
    gpus: list[int | str]
    tensor_parallel_size: int = Field(gt=0)
    trajectory_sharding: Literal["none", "per_gpu_tp1"] = "none"
    replica_base_urls: list[str] = Field(default_factory=list)
    max_cpu_workers_per_gpu: int = Field(default=1, gt=0)
    startup_mode: Literal["serial", "parallel"] = "serial"
    allow_mig_sharing: bool = False
    @model_validator(mode="after")
    def validate_devices(self):
        from runtime.serving.resources import normalize_devices

        devices = normalize_devices(self.gpus, allow_multiple_mig=self.trajectory_sharding == "per_gpu_tp1")
        if self.trajectory_sharding == "per_gpu_tp1":
            if self.tensor_parallel_size != 1:
                raise ValueError("per_gpu_tp1 serving requires tensor_parallel_size=1")
            if self.management != "managed":
                raise ValueError("per_gpu_tp1 serving requires managed serving")
            if len(self.replica_base_urls) != len(devices):
                raise ValueError("per_gpu_tp1 requires one replica_base_urls entry per GPU")
            if len(set(self.replica_base_urls)) != len(self.replica_base_urls):
                raise ValueError("per_gpu_tp1 replica_base_urls must be unique")
            ports = set()
            for url in self.replica_base_urls:
                from urllib.parse import urlparse
                parsed = urlparse(url)
                if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}
                        or not parsed.port or parsed.path != "/v1" or parsed.query or parsed.fragment
                        or parsed.username or parsed.password):
                    raise ValueError("per_gpu_tp1 replica_base_urls must be local HTTP URLs with ports")
                if parsed.port in ports:
                    raise ValueError("per_gpu_tp1 replica ports must be unique, including localhost aliases")
                ports.add(parsed.port)
            if self.base_url != self.replica_base_urls[0]:
                raise ValueError("serving.base_url must equal replica_base_urls[0] for per_gpu_tp1")
            return self
        if self.replica_base_urls:
            raise ValueError("replica_base_urls requires trajectory_sharding=per_gpu_tp1")
        if len(devices) != self.tensor_parallel_size:
            raise ValueError(
                "serving.gpus count must equal serving.tensor_parallel_size"
            )
        return self
    gpu_memory_utilization: float = Field(gt=0, le=1)
    max_model_len: int = Field(gt=0)
    startup_seconds: int = Field(gt=0)
    shutdown_seconds: int = Field(gt=0)
    tool_parser: str | None
    reasoning_parser: str | None
    language_model_only: bool
    dtype: Literal["float16", "bfloat16"] = "float16"
    kv_cache_memory_bytes: int | None = Field(default=None, gt=0)
    max_num_seqs: int = Field(default=16, gt=0)
    max_num_batched_tokens: int = Field(default=1024, gt=0)


class Generation(Strict):
    temperature: float = Field(ge=0)
    top_p: float = Field(gt=0, le=1)
    top_k: int = Field(gt=0)
    min_p: float = Field(default=0.0, ge=0, le=1)
    presence_penalty: float = Field(default=0.0, ge=-2, le=2)
    repetition_penalty: float = Field(default=1.0, gt=0)
    max_tokens: int = Field(gt=0)
    seed: int
    enable_thinking: bool
    preserve_thinking: bool
    thinking_token_budget: int | None = Field(default=None, ge=0)
    require_reasoning_close: bool = False

    @model_validator(mode="after")
    def reasoning_budget(self):
        if self.thinking_token_budget is not None:
            if not self.enable_thinking:
                raise ValueError("thinking_token_budget requires enable_thinking")
            if self.thinking_token_budget >= self.max_tokens:
                raise ValueError("thinking_token_budget must be smaller than max_tokens; reserve output for close and action")
        if self.require_reasoning_close and not self.enable_thinking:
            raise ValueError("require_reasoning_close requires enable_thinking")
        return self


def validate_generation_contract(cfg):
    """One contract for create, clone and every SkillsBench startup/request."""
    Generation.model_validate(cfg["generation"])
    generation, serving = cfg["generation"], cfg["serving"]
    if generation["max_tokens"] >= serving["max_model_len"]:
        raise ValueError("max_tokens leaves no prompt space in frozen max_model_len")
    if generation.get("require_reasoning_close"):
        if serving.get("reasoning_parser") != "qwen3":
            raise ValueError("Explicit reasoning close requires the qualified qwen3 parser")
        if cfg.get("benchmark", {}).get("backend") == "skillsbench":
            capture = cfg.get("capture", {})
            if capture.get("enabled") and not (capture.get("graph_mode") == "FULL"
                    and "think_close" in capture.get("anchors", [])
                    and capture.get("export", {}).get("enabled")):
                raise ValueError("SkillsBench explicit close requires FULL persisted think_close capture")
    context = cfg.get("execution_context", {})
    if context and context.get("generation") != generation:
        raise ValueError("Frozen execution_context.generation differs from effective generation")


def condenser_token_threshold(cfg):
    """Resolve an explicit root token threshold; absent keys keep profile policy."""
    options = cfg.get("agent", {})
    if "condenser_max_tokens" not in options:
        return None
    threshold = options["condenser_max_tokens"]
    if threshold is None:
        threshold = cfg["serving"]["max_model_len"] - cfg["generation"]["max_tokens"] - 1
    if type(threshold) is not int or threshold < 1024:
        raise ValueError("agent.condenser_max_tokens must resolve to at least 1024 tokens; "
                         "automatic threshold is serving.max_model_len - generation.max_tokens - 1")
    return threshold


class Agent(Strict):
    backend: Literal["minisweagent", "openhands"] = "minisweagent"
    profile_ref: str | None = None
    condenser_max_tokens: int | None = Field(default=None, ge=1024)
    condenser_max_size: int = Field(default=80, gt=0)
    condenser_keep_first: int = Field(default=4, ge=0)
    step_limit: int = Field(gt=0)
    cost_limit: float = Field(ge=0)
    max_consecutive_format_errors: int = Field(gt=0)
    loop_repeat_limit: int | None = Field(default=None, ge=2)
    loop_max_period: int = Field(default=7, ge=1, le=7)
    system_template: str
    instance_template: str
    observation_template: str
    format_error_template: str

    @model_validator(mode="after")
    def validate_condenser(self):
        if self.condenser_max_size // 2 - self.condenser_keep_first - 1 <= 0:
            raise ValueError("agent.condenser_keep_first must be less than "
                             "agent.condenser_max_size // 2 - 1")
        return self


class Images(Strict):
    # Harbor image preparation only; NAS imports do not use loading slots.
    load_workers: int = Field(gt=0, le=24)
    reserve_bytes: int = Field(ge=0)
    expansion_factor: float = Field(ge=1)
    minimum_load_bytes: int = Field(ge=0)
    max_reserved_bytes: int | None = Field(default=None, gt=0)
    load_seconds: int = Field(gt=0)
    admission_seconds: int = Field(gt=0)
    cleanup: bool


class LimitsRetry(Strict):
    enabled: bool = False
    retry_statuses: list[Literal["LimitsExceeded", "reasoning_loop"]] = Field(
        default_factory=lambda: ["LimitsExceeded", "reasoning_loop"])
    seed_policy: Literal["repetition_round_offset_v1"] = "repetition_round_offset_v1"

    @model_validator(mode="after")
    def exact_statuses(self):
        if len(self.retry_statuses) != 2 or set(self.retry_statuses) != {"LimitsExceeded", "reasoning_loop"}:
            raise ValueError("limits_retry.retry_statuses must contain exactly LimitsExceeded and reasoning_loop")
        return self


class SelectionRetry(Strict):
    enabled: bool = False
    max_retries: int = Field(default=3, ge=0, le=100)


class Cancellation(Strict):
    control_request_seconds: float = Field(default=3.0, gt=0, le=30)
    cooperative_grace_seconds: float = Field(default=10.0, gt=0, le=300)
    term_grace_seconds: float = Field(default=30.0, gt=0, le=300)
    kill_verify_seconds: float = Field(default=5.0, gt=0, le=60)
    cleanup_seconds: float = Field(default=15.0, gt=0, le=300)


class Preflight(Strict):
    long_checks: bool = True


class OnlineRLFailurePolicy(Strict):
    baseline_failure_reward: float | None = Field(default=None, lt=0, allow_inf_nan=False)
    verifier_error_retries: int | None = Field(default=None, ge=0)


class Execution(Strict):
    online_rl_failure_policy: OnlineRLFailurePolicy | None = None
    sample_completion_token_budget: int | None = Field(default=None, gt=0)
    # Soft RLIMIT_NOFILE for the run supervisor and its managed descendants.
    supervisor_max_open_files: int = Field(default=262144, ge=1024)
    preflight: Preflight = Field(default_factory=Preflight)
    cancellation: Cancellation = Field(default_factory=Cancellation)
    limits_retry: LimitsRetry = Field(default_factory=LimitsRetry)
    selection_retry: SelectionRetry = Field(default_factory=SelectionRetry)
    rollout_workers: int = Field(gt=0)
    harness_workers: int = Field(gt=0)
    infrastructure_retry_limit: int = Field(ge=0)
    pipeline_wall_seconds: int = Field(ge=0)
    startup_failure_limit: int | None = Field(default=None, ge=1)


class Timeouts(Strict):
    container_start_seconds: int = Field(gt=0)
    container_lifetime_seconds: int = Field(gt=0)
    bootstrap_seconds: int = Field(gt=0)
    tool_command_seconds: int = Field(gt=0)
    model_seconds: int = Field(gt=0)
    evaluation_seconds: int = Field(gt=0)
    metadata_request_seconds: int = Field(gt=0)


class Enrichment(Strict):
    anchors: list[Literal["think_open", "think_close"]]
    close_occurrence: Literal["first", "all"]
    token_evidence: Literal["exact", "reconstructed"]


class VLLMHidden(Strict):
    python: str = ".venvs/latent-vllm/bin/python"
    gpus: list[int] = []
    tensor_parallel_size: int = Field(default=1, gt=0)
    max_num_seqs: int = Field(default=16, gt=0)
    max_num_batched_tokens: int = Field(default=4096, gt=0)
    max_model_len: int = Field(default=32768, gt=1)
    max_inflight_requests: int = Field(default=32, gt=0)
    gpu_memory_utilization: float = Field(default=0.8, gt=0, le=1)
    kv_cache_memory_bytes: int | None = Field(default=None, gt=0)
    allow_shared_gpus: bool = False
    min_free_gpu_bytes: int = Field(default=0, ge=0)
    enable_chunked_prefill: bool = True
    enable_prefix_caching: bool = True
    moe_backend: Literal["auto", "triton"] = "auto"
    # None disables the native CPU/device capture storage limits.
    capture_budget_bytes: int | None = Field(default=268435456, gt=0)
    fetch_bytes: int = Field(default=16777216, gt=0)

    @model_validator(mode="after")
    def unique_devices(self):
        if len(set(self.gpus)) != len(self.gpus) or any(g < 0 for g in self.gpus):
            raise ValueError("vLLM GPUs must be unique nonnegative physical indices")
        if self.max_num_batched_tokens < self.max_num_seqs:
            raise ValueError("vLLM token budget must accommodate max_num_seqs")
        if self.allow_shared_gpus and (not self.min_free_gpu_bytes or not self.kv_cache_memory_bytes):
            raise ValueError("Shared replay GPUs require an explicit free-memory floor and KV byte budget")
        return self


class Hidden(Strict):
    python: str
    dtype: Literal["float32", "float16", "bfloat16"]
    device: str
    chunk_size: int = Field(gt=0)
    layers: list[int]
    adapter: Literal["vllm_eager"]
    vllm: VLLMHidden = Field(default_factory=VLLMHidden)


class Benchmark(Strict):
    backend: Literal["swebench", "hero640", "skillsbench", "webarena_verified", "swebench_pro_v2", "terminalbench_2_1"] = "swebench"
    snapshot_ref: str | None = None
    hero_review_enabled: bool = True
    partition: Literal["train", "val", "test", "excluded"] | None


class CaptureExport(Strict):
    enabled: bool = True
    root: str = "hidden/online"
    format: Literal["npz"] = "npz"
    queue_size: int = Field(default=256, gt=0)
    flush_interval_ms: int = Field(default=100, ge=0)
    spool_root: str = "hidden/spool"
    spool_max_bytes: int = Field(default=53687091200, gt=0)
    spool_high_watermark: float = Field(default=0.8, gt=0, lt=1)
    spool_low_watermark: float = Field(default=0.6, gt=0, lt=1)
    shard_max_bytes: int = Field(default=134217728, gt=0)
    upload_workers: int = Field(default=2, gt=0, le=24)
    upload_max_elapsed_seconds: int = Field(default=600, gt=0)

    @model_validator(mode="after")
    def storage_limits(self):
        for name in ("root", "spool_root"):
            path = Path(getattr(self, name))
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"capture.export.{name} must be project relative")
        if self.spool_low_watermark > self.spool_high_watermark:
            raise ValueError("spool watermarks require low <= high")
        if 2 * self.shard_max_bytes >= self.spool_max_bytes:
            raise ValueError("spool must accommodate raw and sealed shard simultaneously")
        return self


class CaptureLogprobs(Strict):
    enabled: bool = False
    probability_semantics: Literal["raw_t1_sampled_token_v1"] = "raw_t1_sampled_token_v1"
    temperature: Literal[1.0] = 1.0
    queue_size: int = Field(default=64, gt=0, le=4096)
    max_request_tokens: int = Field(default=131072, gt=0)
    shard_max_bytes: int = Field(default=4194304, ge=4)
    spool_max_bytes: int = Field(default=1073741824, gt=0)
    failure_policy: Literal["record_and_continue"] = "record_and_continue"


class Capture(Strict):
    enabled: bool = False
    hidden_states_enabled: bool = True
    backend: Literal["easysteer"] = "easysteer"
    mode: Literal["online"] = "online"
    graph_mode: Literal["FULL"] = "FULL"
    # Zero delegates prompt chunking to the native scheduler.
    prefill_token_chunk_size: int = Field(default=0, ge=0)
    allow_unsupported_gdn: bool = False
    anchors: list[Literal["think_open", "reasoning_newline", "think_close"]] = [
        "think_open",
        "reasoning_newline",
        "think_close",
    ]
    newline_policy: Literal["all", "double_only"] = "all"
    newline_token_source: Literal["tokenizer"] = "tokenizer"
    layers: list[int] = []
    dtype: Literal["float32", "float16", "bfloat16"] = "float16"
    prefix_cache_policy: Literal["safe_boundary"] = "safe_boundary"
    capture_stage: Literal["post_steering"] = "post_steering"
    failure_policy: Literal["record_and_continue", "block_rollout"] = "record_and_continue"
    control_host: str = "127.0.0.1"
    control_port: int = Field(default=0, ge=0, le=65535)
    control_seconds: int = Field(default=30, gt=0)
    receipt_workers: int = Field(default=4, ge=1, le=128)
    control_workers: int = Field(default=2, ge=1, le=128)
    flush_timeout_seconds: int | None = Field(default=None, gt=0)
    finalize_request_seconds: int | None = Field(default=None, gt=0)
    admission_seconds: int | None = Field(default=None, gt=0)
    finalize_seconds: int = Field(default=120, gt=0)
    publication_seconds: int = Field(default=3600, gt=0)
    export: CaptureExport = Field(default_factory=CaptureExport)
    logprobs: CaptureLogprobs = Field(default_factory=CaptureLogprobs)

    @model_validator(mode="after")
    def raw_logprob_capture(self):
        if self.enabled and not (self.hidden_states_enabled or self.logprobs.enabled):
            raise ValueError("Capture requires hidden states or online logprobs")
        if self.logprobs.enabled:
            if not self.enabled or not self.export.enabled:
                raise ValueError("capture.logprobs requires persisted native capture")
            if self.logprobs.max_request_tokens * 4 > self.logprobs.shard_max_bytes:
                raise ValueError("raw logprob request must fit its bounded shard")
            if self.logprobs.shard_max_bytes * 2 >= self.logprobs.spool_max_bytes:
                raise ValueError("raw logprob spool must accommodate atomic shard writes")
        return self


class Steering(Strict):
    backend: Literal["easysteer"]
    enabled: bool
    payload: str | None


class Paths(Strict):
    nas_root: str
    artifact_roots: dict[str, str] = Field(default_factory=dict)
    artifact_scan_roots: list[str] = Field(default_factory=list)


class Difficulty(Strict):
    estimator: None
    ridge_probe: RidgeProbe | None = None


class Action(Strict):
    taxonomy: None


class ParallelReasoningLoop(Strict):
    enabled: bool = False
    include_post_close: bool = False
    min_generated_tokens: int = Field(default=2048, ge=1, le=81920)
    repeat_count: int = Field(default=8, ge=2, le=32)
    max_period_tokens: int = Field(default=2048, ge=1, le=8192)
    min_repeated_tokens: int = Field(default=1024, ge=1, le=65536)
    check_interval_tokens: int = Field(default=64, ge=1, le=1024)


class ParallelLoopEscape(Strict):
    enabled: bool = False


class ParallelConsensus(Strict):
    retention_ratio: float = Field(default=0.5, gt=0, le=1, allow_inf_nan=False)
    min_retained_branches: int = Field(default=2, ge=2)
    rule: Literal["exact_action"] = "exact_action"
    tie_policy: Literal["estimator_score"] = "estimator_score"


class Parallel(Strict):
    """Optional branch selection; the predictor is supplied by a later adapter."""

    enabled: bool = False
    mode: Literal["parallel", "parallel_baseline", "parallel_consensus"] = "parallel"
    branch_count: int = Field(default=2, gt=0, le=32)
    policy: Literal["first_step", "every_k_steps", "every_step"] = "first_step"
    every_k_steps: int | None = Field(default=None, gt=0)
    estimator_ref: str | None = None
    max_inflight_branches: int = Field(default=16, gt=0, json_schema_extra={"readOnly": True})
    dynamic_branch_admission: bool = False
    request_admission: Literal["capacity_only", "round_robin_by_trajectory"] = "capacity_only"
    dycon_candidate_portion: int = Field(default=1, ge=1)
    admission_timeout_seconds: int = Field(default=1800, gt=0, le=28800)
    score_timeout_ms: int = Field(default=200, ge=1, le=30000)
    control_request_seconds: int | None = Field(default=None, gt=0)
    results_wait_seconds: int = Field(default=0, ge=0)
    result_workers: int = Field(default=16, ge=1, le=128)
    decision_ttl_seconds: int = Field(default=28860, gt=0)
    persist_all_branch_close: bool = True
    save_sites: list[int] = []
    fallback_policy: Literal["first_valid", "stop"] = "first_valid"
    validation_repetitions: int = Field(default=0, ge=0, le=10)
    consensus: ParallelConsensus | None = None
    reasoning_loop: ParallelReasoningLoop = Field(default_factory=ParallelReasoningLoop)
    loop_escape: ParallelLoopEscape = Field(default_factory=ParallelLoopEscape)

    @model_validator(mode="after")
    def validate_policy(self):
        if self.request_admission == "round_robin_by_trajectory" and not self.dynamic_branch_admission:
            raise ValueError("round-robin request admission requires dynamic_branch_admission=true")
        if self.mode == "parallel_consensus" and self.enabled:
            if self.branch_count <= 1:
                raise ValueError("parallel consensus requires branch_count > 1")
            if not self.estimator_ref:
                raise ValueError("parallel consensus requires estimator_ref")
            if self.consensus is None:
                self.consensus = ParallelConsensus()
            if self.consensus.min_retained_branches > self.branch_count:
                raise ValueError("parallel consensus min_retained_branches is invalid")
            if self.fallback_policy != "stop":
                raise ValueError("parallel consensus requires fallback_policy=stop")
        if self.mode == "parallel_baseline":
            if not self.enabled:
                raise ValueError("parallel baseline requires enabled=true")
            if self.branch_count <= 1:
                raise ValueError("parallel baseline requires branch_count > 1")
            if not self.reasoning_loop.enabled:
                raise ValueError("parallel baseline requires reasoning_loop.enabled=true")
            if not self.estimator_ref:
                raise ValueError("parallel baseline requires estimator_ref")
        if self.policy == "every_k_steps" and self.every_k_steps is None:
            raise ValueError("parallel.every_k_steps is required for every_k_steps")
        if self.policy != "every_k_steps" and self.every_k_steps is not None:
            raise ValueError("parallel.every_k_steps is only valid for every_k_steps")
        if self.enabled and self.branch_count > 1 and not self.persist_all_branch_close:
            raise ValueError("parallel rollout requires all branch close hidden to be persisted")
        if len(set(self.save_sites)) != len(self.save_sites) or any(x < 0 for x in self.save_sites):
            raise ValueError("parallel.save_sites must contain unique nonnegative sites")
        return self


class WebArenaImages(Strict):
    source_root: str
    revision: str
    store: str
    hard_per_type: int = Field(gt=0)
    non_hard_per_type: int = Field(gt=0)
    seed: int
    workers: int = Field(default=4, gt=0, le=8)
    host_proxy: str | None = None
    wikipedia_build: bool = False


class SkillsBenchImages(Strict):
    source_root: str
    revision: str
    store: str
    workers: int = Field(gt=0, le=16)
    build_seconds: int = Field(gt=0)
    reserve_bytes: int = Field(ge=0)
    host_proxy: str | None
    build_proxy: str
    manage_build_proxy: bool = False
    task_compatibility: dict[str, dict] = Field(default_factory=dict)
    verified_wheels: dict[str, list[dict]] = Field(default_factory=dict)
    source_overrides: dict[str, dict] = Field(default_factory=dict)
    python_read_seconds: int = Field(default=60, gt=0)
    python_index: str
    ubuntu_mirror: str
    debian_mirror: str
    mirror_no_proxy: str
    docker_context: str
    builder_name: str


class WebArena(Strict):
    environment_pool_ref: str
    browser_image_ref: str
    observation_type: Literal["accessibility_tree"] = "accessibility_tree"
    action_protocol: Literal["bash_browser_id_v1"] = "bash_browser_id_v1"
    environment_slots: int = Field(default=1, gt=0)
    reset_policy: Literal["per_attempt"] = "per_attempt"
    max_browser_actions: int = Field(default=30, gt=0)
    evaluator_python: str = ".venvs/webarena-eval/bin/python"
    evaluator_timeout_seconds: int = Field(default=120, gt=0)


class HarborTaskPreparation(Strict):
    cpu_affinity: bool = False
    sshd_runtime_directory: bool = False
    system_packages: list[str] = Field(default_factory=list)
    post_verifier_diagnostics: dict[str, str] = Field(default_factory=dict)
    python_constraints: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_packages(self):
        if len(set(self.system_packages)) != len(self.system_packages) or any(
                not re.fullmatch(r"[a-z0-9][a-z0-9+.-]*(?:=[A-Za-z0-9+:~.\-]+)?", p)
                for p in self.system_packages):
            raise ValueError("Invalid or duplicate task system package")
        if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*==[A-Za-z0-9_.+!-]+", item)
               for item in self.python_constraints):
            raise ValueError("Task Python constraints require exact package==version pins")
        if any(not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", name)
               or not command.strip() or len(command) > 8192
               for name, command in self.post_verifier_diagnostics.items()):
            raise ValueError("Invalid task diagnostic artifact name/command")
        return self


class Harbor(Strict):
    runtime_ref: str
    image_store: str
    cpu_quota: Literal["strict", "unenforced_with_receipt"] = "strict"
    network_transport: Literal["unix_model_v1"] = "unix_model_v1"
    host_proxy: str | None = None
    seed_stores: list[str] = Field(default_factory=list)
    terminal_policy: Literal["terminalbench-live-v1"] | None = None
    task_python_index: str | None = None
    task_apt_mirror: str | None = None
    task_resource_cache: str | None = None
    task_resource_cache_sha256: str | None = None
    task_preparation: dict[str, HarborTaskPreparation] | None = None

    @model_validator(mode="after")
    def validate_task_package_mirrors(self):
        for field, value in (("task_python_index", self.task_python_index),
                             ("task_apt_mirror", self.task_apt_mirror)):
            if value is None:
                continue
            parsed = urlsplit(value)
            if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None or
                    parsed.password is not None or parsed.query or parsed.fragment):
                raise ValueError(f"harbor.{field} must be an HTTPS URL without credentials or query")
        if self.task_apt_mirror is not None and not re.fullmatch(
                r"https://[A-Za-z0-9.-]+(?::[0-9]{1,5})?/[A-Za-z0-9._~/-]+", self.task_apt_mirror):
            raise ValueError("harbor.task_apt_mirror contains unsafe characters")
        return self


from rollout.key_steps.config import KeyStepConfig


class Config(Strict):
    key_steps: KeyStepConfig | None = None
    schema_version: Literal[1]
    paths: Paths
    benchmark: Benchmark
    sandbox: Sandbox = Field(default_factory=Sandbox)
    model: Model
    serving: Serving
    generation: Generation
    agent: Agent
    environment: Environment
    images: Images
    skillsbench_images: SkillsBenchImages | None = None
    webarena_images: WebArenaImages | None = None
    webarena: WebArena | None = None
    harbor: Harbor | None = None
    execution: Execution
    timeouts: Timeouts
    enrichment: Enrichment
    hidden: Hidden
    difficulty: Difficulty
    action: Action
    steering: Steering
    capture: Capture = Field(default_factory=Capture)
    parallel: Parallel = Field(default_factory=Parallel)

    @model_validator(mode="before")
    @classmethod
    def derive_branch_capacity(cls, raw, info: ValidationInfo):
        # Frozen snapshots retain their historical capacity and hash. Editable
        # inputs expose only serving.max_num_seqs; never silently ignore a knob.
        if (info.context or {}).get("frozen_snapshot"):
            return raw
        if isinstance(raw, dict):
            parallel = raw.get("parallel", {})
            if isinstance(parallel, dict) and "max_inflight_branches" in parallel:
                raise ValueError("parallel.max_inflight_branches is derived from "
                                 "serving.max_num_seqs and cannot be configured")
            raw = with_derived_parallel_capacity(raw)
        return raw

    @model_validator(mode="after")
    def cross_fields(self):
        from core.backends import capabilities
        capabilities(self.model_dump())
        if self.agent.backend == 'openhands' and 'condenser_max_tokens' in self.agent.model_fields_set:
            condenser_token_threshold(self.model_dump())
        if self.execution.sample_completion_token_budget is not None and (
                self.benchmark.backend != 'skillsbench' or self.agent.backend != 'openhands'):
            raise ValueError('sample_completion_token_budget currently requires SkillsBench/OpenHands')
        if self.benchmark.backend == "webarena_verified" and self.webarena is None:
            raise ValueError("WebArena Verified requires webarena runtime configuration")
        if self.benchmark.backend in {"swebench_pro_v2", "terminalbench_2_1"} and self.harbor is None:
            raise ValueError("Harbor benchmarks require a pinned worker/runtime configuration")
        if self.harbor and self.harbor.terminal_policy is not None and self.benchmark.backend != "terminalbench_2_1":
            raise ValueError("harbor.terminal_policy requires terminalbench_2_1")
        if self.harbor and any(getattr(self.harbor, name) is not None
                               for name in ("task_python_index", "task_apt_mirror", "task_resource_cache", "task_preparation")) and (
                self.benchmark.backend != "terminalbench_2_1"):
            raise ValueError("Harbor task package mirrors require terminalbench_2_1")
        validate_generation_contract(self.model_dump())
        if self.capture.logprobs.enabled:
            if self.serving.management != "managed" or self.serving.tensor_parallel_size != 1:
                raise ValueError("raw T=1 capture requires managed TP=1 serving")
            if self.steering.enabled:
                raise ValueError("raw T=1 capture currently requires an unsteered base model")
        if self.steering.enabled != bool(self.steering.payload):
            raise ValueError("Enabled steering requires a payload; disabled steering must not have one")
        if self.timeouts.bootstrap_seconds >= self.timeouts.container_lifetime_seconds:
            raise ValueError("Bootstrap must fit container lifetime")
        if len(set(self.hidden.layers)) != len(self.hidden.layers) or any(x < 0 for x in self.hidden.layers):
            raise ValueError("Hidden layers must be unique nonnegative indices")
        if len(set(self.capture.layers)) != len(self.capture.layers) or any(
            x < 0 for x in self.capture.layers
        ):
            raise ValueError("Capture layers must be unique nonnegative indices")
        if self.capture.enabled and self.capture.prefix_cache_policy != "safe_boundary":
            raise ValueError("Online capture requires the safe_boundary cache policy")
        if self.capture.enabled and self.serving.management != "managed":
            raise ValueError("Online capture requires managed serving")
        if not self.capture.anchors or len(set(self.capture.anchors)) != len(self.capture.anchors):
            raise ValueError("Capture anchors must be nonempty and unique")
        if self.capture.enabled and self.capture.prefill_token_chunk_size != 0:
            raise ValueError("Production online capture requires native prefill_token_chunk_size=0")
        if (self.parallel.enabled and self.parallel.branch_count > 1
                and not self.parallel.dynamic_branch_admission
                and self.parallel.max_inflight_branches < self.parallel.branch_count):
            raise ValueError("parallel capacity must accommodate one decision")
        if (self.parallel.enabled and self.parallel.branch_count > 1
                and not (self.capture.enabled and self.capture.hidden_states_enabled)):
            raise ValueError("parallel rollout requires online capture for branch hidden")
        if self.parallel.enabled and self.parallel.branch_count > 1:
            if not self.capture.export.enabled or "think_close" not in self.capture.anchors:
                raise ValueError("parallel requires persistent think_close capture")
            if not self.generation.enable_thinking or not self.parallel.estimator_ref:
                raise ValueError("parallel requires thinking and external estimator_ref")
            if not self.parallel.save_sites or not set(self.parallel.save_sites) <= set(self.capture.layers):
                raise ValueError("parallel.save_sites must be a nonempty subset of capture.layers")
            if self.parallel.max_inflight_branches > self.serving.max_num_seqs:
                raise ValueError("parallel capacity must not exceed serving.max_num_seqs")
            if self.parallel.decision_ttl_seconds <= self.timeouts.model_seconds:
                raise ValueError("parallel reservation TTL must exceed model request timeout")
        return self


class UniqueLoader(yaml.SafeLoader):
    pass


def unique_mapping(loader, node, deep=False):
    result = {}
    for k, v in node.value:
        key = loader.construct_object(k, deep=deep)
        if key in result:
            raise ValueError(f"Duplicate YAML key: {key}")
        result[key] = loader.construct_object(v, deep=deep)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)


def with_derived_parallel_capacity(cfg):
    """Copy a new/revised config; capacity is per serving replica, not per run."""
    result = copy.deepcopy(cfg)
    if isinstance(result.get("parallel"), dict):
        result["parallel"]["max_inflight_branches"] = result["serving"].get(
            "max_num_seqs", Serving.model_fields["max_num_seqs"].default)
    return result


def resolve(path, overrides=()):
    path = Path(path).resolve()
    raw = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueLoader)
    # Optional defaults preserve old config files while allowing dotted overrides.
    # Existing keys still undergo strict validation; unknown keys are not discarded.
    hidden = raw.get("hidden", {})
    options = VLLMHidden().model_dump()
    options.update(hidden.get("vllm", {}))
    hidden["vllm"] = options
    for item in overrides:
        dotted, value = item.split("=", 1)
        if dotted == "parallel.max_inflight_branches":
            raise ValueError("parallel.max_inflight_branches is derived from "
                             "serving.max_num_seqs and cannot be configured")
        target = raw
        keys = dotted.split(".")
        for key in keys[:-1]:
            target = target[key]
        allowed_identity_fields = {"benchmark.backend", "benchmark.snapshot_ref",
                                   "agent.backend", "agent.profile_ref", "agent.condenser_max_size",
                                   "agent.condenser_keep_first", "agent.condenser_max_tokens", "serving.allow_mig_sharing",
                                   "model.verify_identity"}
        if keys[-1] not in target and dotted not in allowed_identity_fields:
            raise ValueError(f"Unknown config field: {dotted}")
        target[keys[-1]] = yaml.safe_load(value)
    return resolve_values(raw, path, overrides=overrides)


def resolve_values(raw, path, *, overrides=(), run_policy=False, source_sha256=None):
    """Resolve validated in-memory input using the same rules as root YAML."""
    path = Path(path).resolve()
    if run_policy:
        from core.parallel_policy import RunConfig
        schema = RunConfig
    else:
        schema = Config
    cfg = schema.model_validate(raw).model_dump()
    if run_policy:
        # Preserve absent optional policy members when revising legacy inputs.
        # Explicit nulls remain distinct from missing values in revision diffs.
        def prune_implicit_nulls(value, source):
            if not isinstance(value, dict) or not isinstance(source, dict):
                return
            for key in list(value):
                if key not in source and value[key] is None:
                    del value[key]
                elif key in source:
                    prune_implicit_nulls(value[key], source[key])
        prune_implicit_nulls(cfg.get('parallel', {}), raw.get('parallel', {}))
    # New serving modes must not change hashes of existing YAML configurations.
    if 'hero_review_enabled' not in raw['benchmark']:
        cfg['benchmark'].pop('hero_review_enabled', None)
    for field in ("trajectory_sharding", "replica_base_urls", "max_cpu_workers_per_gpu", "startup_mode", "lora"):
        if field not in raw["serving"]:
            cfg["serving"].pop(field, None)
    for section, fields in (("agent", ("backend", "profile_ref", "condenser_max_size", "condenser_keep_first", "condenser_max_tokens")),
                            ("benchmark", ("backend", "snapshot_ref"))):
        for field in fields:
            if field not in raw[section] and not any(item.startswith(section + "." + field + "=")
                                                      for item in overrides):
                cfg[section].pop(field, None)
    if "webarena_images" not in raw:
        cfg.pop("webarena_images", None)
    if "webarena" not in raw:
        cfg.pop("webarena", None)
    if "harbor" not in raw:
        cfg.pop("harbor", None)
    else:
        for field in ("terminal_policy", "task_python_index", "task_apt_mirror", "task_resource_cache", "task_resource_cache_sha256", "task_preparation"):
            if field not in raw["harbor"]:
                cfg["harbor"].pop(field, None)
    if "skillsbench_images" not in raw:
        cfg.pop("skillsbench_images", None)
    # Preserve legacy config hashes when the optional identity switch is absent.
    if "verify_identity" not in raw["model"]:
        cfg["model"].pop("verify_identity", None)
    if "preflight" not in raw["execution"]:
        cfg["execution"].pop("preflight", None)
    if "cancellation" not in raw["execution"]:
        cfg["execution"].pop("cancellation", None)
    if "online_rl_failure_policy" not in raw["execution"]:
        cfg["execution"].pop("online_rl_failure_policy", None)
    if "limits_retry" not in raw["execution"]:
        cfg["execution"].pop("limits_retry", None)
    if "selection_retry" not in raw["execution"]:
        cfg["execution"].pop("selection_retry", None)
    if 'startup_failure_limit' not in raw['execution']:
        cfg['execution'].pop('startup_failure_limit', None)
    if 'sample_completion_token_budget' not in raw['execution']:
        cfg['execution'].pop('sample_completion_token_budget', None)
    if 'supervisor_max_open_files' not in raw['execution']:
        cfg['execution'].pop('supervisor_max_open_files', None)
    for field in ("request_admission", "dycon_candidate_portion"):
        if field not in raw.get("parallel", {}):
            cfg["parallel"].pop(field, None)
    # Adding host storage configuration must not alter legacy config identities.
    if "docker_data_root" not in raw["environment"]:
        cfg["environment"].pop("docker_data_root", None)
    # Adding optional loop protection must not change legacy config identities.
    for field in ("loop_repeat_limit", "loop_max_period"):
        if field not in raw["agent"]:
            cfg["agent"].pop(field)
    # Preserve old snapshot/config identities when the new optional pilot is absent.
    if "ridge_probe" not in raw.get("difficulty", {}):
        cfg["difficulty"].pop("ridge_probe")
    if "key_steps" not in raw:
        cfg.pop("key_steps", None)
    if "parallel" not in raw:
        cfg.pop("parallel")
    elif "reasoning_loop" not in raw["parallel"]:
        cfg["parallel"].pop("reasoning_loop")
    if "include_post_close" not in raw.get("parallel", {}).get("reasoning_loop", {}):
        cfg.get("parallel", {}).get("reasoning_loop", {}).pop("include_post_close", None)
    if "loop_escape" not in raw.get("parallel", {}):
        cfg.get("parallel", {}).pop("loop_escape", None)
    if "mode" not in raw.get("parallel", {}):
        cfg.get("parallel", {}).pop("mode", None)
    if cfg.get("parallel", {}).get("consensus") is None:
        cfg.get("parallel", {}).pop("consensus", None)
    root = path.parent
    if cfg.get("parallel", {}).get("enabled") and cfg["parallel"]["branch_count"] > 1:
        from runtime.serving.parallel import artifact_contract

        options = cfg["parallel"]
        options["estimator_ref"] = str((root / options["estimator_ref"]).absolute())
        contract = artifact_contract(options["estimator_ref"], model_fingerprint=cfg["model"]["fingerprint"])
        if not set(contract["sites"]) <= set(options["save_sites"]):
            raise ValueError("Predictor sites must be included in parallel.save_sites")
        options["estimator_sha256"] = sha256(options["estimator_ref"])
    cfg["hidden"]["vllm"]["python"] = str((root / cfg["hidden"]["vllm"]["python"]).absolute())
    for section, field in [
        ("model", "path"),
        ("environment", "wheelhouse"),
        ("environment", "requirements_cache"),
        ("serving", "python"),
        ("hidden", "python"),
        ("steering", "payload"),
    ]:
        value = cfg[section][field]
        if value is not None:
            cfg[section][field] = str((root / value).absolute())
    if cfg.get("harbor", {}).get("task_resource_cache"):
        cache_path = (root / cfg["harbor"]["task_resource_cache"]).resolve()
        cfg["harbor"]["task_resource_cache"] = str(cache_path)
        cfg["harbor"]["task_resource_cache_sha256"] = sha256(cache_path)
    cfg.update(project_root=str(root), config_source=str(path), overrides=list(overrides))
    if cfg["steering"]["enabled"]:
        cfg["steering"]["payload_sha256"] = sha256(cfg["steering"]["payload"])
    cfg["config_source_sha256"] = source_sha256 if source_sha256 is not None else sha256(path)
    cfg["config_hash"] = hash_json(cfg)
    return cfg


def snapshot(cfg, run_id, selection):
    assert_frozen(cfg)
    run_id = identifier(run_id)
    artifact_roots(cfg, "run")
    target_root = Path(cfg.get("paths", {}).get("artifact_roots", {}).get("run", cfg["project_root"])).resolve()
    run = target_root / "runs" / run_id
    run.parent.mkdir(parents=True, exist_ok=True)
    run.mkdir(parents=True, exist_ok=False)
    # Keep legacy project-root/runs/<id> callers working while the physical run is elsewhere.
    alias = Path(cfg["project_root"]) / "runs" / run_id
    if alias != run and not alias.exists():
        alias.parent.mkdir(parents=True, exist_ok=True)
        alias.symlink_to(run, target_is_directory=True)
    frozen = copy.deepcopy(cfg)
    if target_root != Path(cfg["project_root"]).resolve():
        frozen["run_storage_root"] = str(target_root)
        frozen["config_hash"] = hash_json({k: v for k, v in frozen.items() if k != "config_hash"})
    frozen["selection"] = selection
    frozen["selection_sha256"] = hash_json(selection)
    write_json(run / "resolved-config.json", frozen)
    write_json(run / "selection.json", selection)
    return run


def load_snapshot(root, run_id):
    run_id = identifier(run_id)
    candidates = [Path(root).resolve() / "runs" / run_id]
    config_path = Path(root).resolve() / "config.yaml"
    if config_path.exists():
        try:
            raw = yaml.load(config_path.read_text(encoding="utf-8"), Loader=UniqueLoader) or {}
        except yaml.YAMLError:
            raw = {}
        for value in raw.get("paths", {}).get("artifact_scan_roots", []):
            candidate = Path(value).expanduser().resolve() / "runs" / run_id
            if candidate not in candidates:
                candidates.append(candidate)
        preferred = raw.get("paths", {}).get("artifact_roots", {}).get("run")
        if preferred:
            candidate = Path(preferred).expanduser().resolve() / "runs" / run_id
            if candidate not in candidates:
                candidates.insert(0, candidate)
    run_dir = next((candidate for candidate in candidates if (candidate / "resolved-config.json").exists()), None)
    if run_dir is None:
        raise FileNotFoundError(f"Run snapshot not found: {run_id}")
    cfg = read_json(run_dir / "resolved-config.json")
    if Path(cfg["project_root"]).resolve() != Path(root).resolve():
        raise ValueError("Run snapshot belongs to another project")
    expected = cfg["config_hash"]
    base = {k: v for k, v in cfg.items() if k not in {"config_hash", "selection", "selection_sha256"}}
    if hash_json(base) != expected:
        raise ValueError("Run configuration snapshot was modified")
    if hash_json(cfg["selection"]) != cfg["selection_sha256"]:
        raise ValueError("Frozen run selection was modified")
    if "parallel_policy" in cfg:
        from core.parallel_policy import validate_policy_snapshot

        validate_policy_snapshot(cfg, run_dir)
    return cfg


def require_model(cfg):
    if not all(cfg["model"][k] for k in ["path", "fingerprint", "served_name"]):
        raise ValueError(
            "Model path, fingerprint and served_name are intentionally unset; configure them first"
        )
    if not Path(cfg["model"]["path"]).is_dir():
        raise FileNotFoundError(cfg["model"]["path"])


def assert_frozen(cfg):
    base = {k: v for k, v in cfg.items() if k not in {"config_hash", "selection", "selection_sha256"}}
    if hash_json(base) != cfg["config_hash"]:
        raise ValueError("Resolved configuration was modified after hashing")


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--set", action="append", default=[])
    a = p.parse_args()
    print(json.dumps(resolve(a.config, a.set), indent=2))
