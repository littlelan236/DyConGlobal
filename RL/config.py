"""Strict, independent LoRA configuration. No Torch imports in configuration/CLI."""

from pathlib import Path
import math
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.io import identifier
from RL.grpo.advantage import CONSENSUS_ADVANTAGE_POLICIES

PositiveInt = Annotated[int, Field(gt=0)]
NonnegativeInt = Annotated[int, Field(ge=0)]
PositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]
NonnegativeFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ConfigMigration(Strict):
    source_schedule_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    target_schedule_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    reason: Annotated[str, Field(min_length=1)]


class Start(Strict):
    mode: Literal["fresh", "resume", "warm_start", "append_resume"]
    checkpoint: str | None
    extension_manifest: str | None = None
    extend_baseline_epochs: bool = False
    config_migration: ConfigMigration | None = None
    optimizer_backend_migration: ConfigMigration | None = None

    @model_validator(mode="after")
    def check_start(self):
        if (self.mode == "fresh") != (self.checkpoint is None):
            raise ValueError("fresh requires null checkpoint; resume/warm_start require a concrete directory")
        if self.extend_baseline_epochs and self.mode != "resume":
            raise ValueError("extend_baseline_epochs requires resume")
        if (self.mode == "append_resume") != (self.extension_manifest is not None):
            raise ValueError("append_resume requires an explicit extension_manifest; other modes forbid it")
        return self


class Run(Strict):
    attempt_id: str
    mode: Literal["dry-run", "smoke"]
    seed: Annotated[int, Field(ge=0, lt=2**32)]
    start: Start

    @model_validator(mode="after")
    def check_id(self):
        identifier(self.attempt_id)
        return self


class Model(Strict):
    path: str
    dtype: Literal["bfloat16", "float32"]
    attention_backend: Literal["sdpa"]
    gradient_checkpointing: Literal[True]
    # GDN is selected explicitly so installing an optional package cannot
    # change the numerical path of an existing training configuration.
    gdn_backend: Literal["reference_pytorch", "fla_chunk"] = "reference_pytorch"


class Lora(Strict):
    rank: PositiveInt
    alpha: PositiveInt
    dropout: Annotated[float, Field(ge=0, lt=1, allow_inf_nan=False)]
    target_scope: Literal["text_backbone_all_linear"]


class Runtime(Strict):
    gpu: NonnegativeInt | Annotated[str, Field(pattern=r"^MIG-[0-9a-fA-F-]{36}$")] | None = None
    gpus: list[NonnegativeInt] | None = None
    distributed_timeout_seconds: Annotated[int, Field(ge=30, le=86400)] = 3600
    data_preparation_async: bool = False
    topology_policy: Literal["exact", "preserve_updates"] = "exact"
    bf16_allow_reduced_precision_reduction: bool = False
    bf16_allow_split_k: bool = True
    cuda_allocator: "CudaAllocator" = Field(default_factory=lambda: CudaAllocator())
    output_root: str

    @model_validator(mode="after")
    def check_devices(self):
        if self.bf16_allow_reduced_precision_reduction and not self.bf16_allow_split_k:
            raise ValueError("BF16 reduced-precision reduction requires bf16_allow_split_k=true")
        if (self.gpu is None) == (self.gpus is None):
            raise ValueError("Specify exactly one of runtime.gpu or runtime.gpus")
        if self.gpus is not None and (len(self.gpus) not in {1, 2, 4, 8} or len(set(self.gpus)) != len(self.gpus)):
            raise ValueError("runtime.gpus requires 1, 2, 4 or 8 distinct physical GPU indexes")
        return self


class CudaAllocator(Strict):
    """Allocator options applied before the first CUDA context is created."""
    expandable_segments: bool = True
    backend: Literal["native", "cudaMallocAsync"] | None = None


class HostOffload(Strict):
    """Opt-in scoped reclamation; includes other process-wide pinned users."""
    enabled: bool = False
    reclaim_policy: Literal["after_use", "bounded_reuse"] = "after_use"
    allocator_budget_gib: PositiveFloat = 2.0
    cache_limit_gib: NonnegativeFloat = 0.25
    reserve_gib: PositiveFloat = 8.0
    reserve_fraction: Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)] = 0.1

    @model_validator(mode="after")
    def check_cache(self):
        if self.cache_limit_gib >= self.allocator_budget_gib:
            raise ValueError("host_offload.cache_limit_gib must be below allocator_budget_gib")
        return self


class MemoryPressure(Strict):
    device_headroom_gib: PositiveFloat = 8.0
    retry_headroom_increment_gib: PositiveFloat = 4.0
    max_retries: Annotated[int, Field(ge=0, le=3)] = 2


class AdamMomentOffload(Strict):
    mode: Literal["disabled", "memory_pressure"] = "disabled"
    backend: Literal["gpu_streamed_fp32_v1"] = "gpu_streamed_fp32_v1"
    host_state_budget_gib: PositiveFloat = 16.0
    node_state_budget_gib: PositiveFloat = 64.0
    tile_pair_mib: Annotated[int, Field(ge=1, le=256)] = 64
    gpu_scratch_budget_mib: PositiveInt = 256
    pinned_staging_budget_mib: PositiveInt = 512
    low_watermark_gib: PositiveFloat = 12.0
    high_watermark_gib: PositiveFloat = 20.0
    restore_stable_windows: PositiveInt = 3
    min_residency_windows: PositiveInt = 3
    max_restore_gib_per_window: PositiveFloat = 2.0

    @model_validator(mode="after")
    def check_budgets(self):
        if self.high_watermark_gib <= self.low_watermark_gib:
            raise ValueError("Adam high watermark must exceed low watermark")
        if self.gpu_scratch_budget_mib < self.tile_pair_mib * 4:
            raise ValueError("Adam scratch must cover input pair and functional temporaries (4 x tile pair)")
        if self.pinned_staging_budget_mib < self.tile_pair_mib + 1:
            raise ValueError("Adam staging must cover one charged tile pair including allocator rounding")
        if self.node_state_budget_gib < self.host_state_budget_gib:
            raise ValueError("Node Adam budget must cover rank budget")
        return self


class Memory(Strict):
    loss_chunk_tokens: NonnegativeInt = 0
    mlp_chunk_tokens: NonnegativeInt = 0
    exact_length: bool = False
    attention_policy: Literal["auto", "flash_only"] = "auto"
    activation_offload: Literal["none", "checkpoint_boundary", "auto", "memory_pressure"] = "none"
    host_budget_gib: PositiveFloat | None = 64.0
    shared_trace_host_budget_gib: PositiveFloat | None = None
    offload_host_reserve_gib: NonnegativeFloat = 0.0
    profile_first_update: bool = False
    auto_offload: "AutoOffload" = Field(default_factory=lambda: AutoOffload())
    oom_retry: "OOMRetry" = Field(default_factory=lambda: OOMRetry())
    # None preserves the legacy behavior; when supplied, baseline trace retries
    # are independent from whole-update retries.
    trace_oom_retry: "OOMRetry | None" = None
    memory_telemetry: "MemoryTelemetry" = Field(default_factory=lambda: MemoryTelemetry())
    host_offload: HostOffload = Field(default_factory=HostOffload)
    memory_pressure: MemoryPressure = Field(default_factory=MemoryPressure)
    adam_moment_offload: AdamMomentOffload = Field(default_factory=AdamMomentOffload)

    @model_validator(mode="after")
    def check_pressure(self):
        shared = self.shared_trace_host_budget_gib
        if shared is None and self.host_budget_gib is None:
            raise ValueError("host_budget_gib=null requires a shared trace host budget")
        if shared is not None and (
                self.host_budget_gib is not None or self.activation_offload != "checkpoint_boundary"
                or not self.offload_host_reserve_gib or not self.host_offload.enabled
                or self.host_offload.reclaim_policy != "after_use"
                or self.host_offload.allocator_budget_gib != shared):
            raise ValueError("Shared trace budget requires host_budget_gib=null, checkpoint_boundary, "
                             "a host reserve and managed after_use reclamation with the same budget")
        adam = self.adam_moment_offload
        if adam.mode != "disabled":
            if not self.host_offload.enabled:
                raise ValueError("Adam offload requires managed host_offload.enabled")
            if adam.pinned_staging_budget_mib / 1024 >= self.host_offload.allocator_budget_gib:
                raise ValueError("Adam pinned staging is a subset of the process allocator budget")
        if self.activation_offload == "memory_pressure" and not self.host_offload.enabled:
            raise ValueError("memory_pressure requires host_offload.enabled with an actual allocation budget")
        return self


class Supervision(Strict):
    mode: Literal["labels", "explicit_mask", "uniform"] = "labels"
    max_targets_per_sample: PositiveInt | None = None

    @model_validator(mode="after")
    def check_selection(self):
        if (self.mode == "uniform") != (self.max_targets_per_sample is not None):
            raise ValueError("Only uniform supervision requires max_targets_per_sample; other modes require null")
        return self


class AutoOffload(Strict):
    prompt_tokens_threshold: NonnegativeInt = 49152
    sequence_tokens_threshold: NonnegativeInt = 49152
    device_headroom_gib: PositiveFloat = 8.0


class OOMRetry(Strict):
    enabled: bool = False
    max_retries: Annotated[int, Field(ge=0, le=1)] = 1


class MemoryTelemetry(Strict):
    enabled: bool = True
    granularity: Literal["step", "phase"] = "phase"


class Training(Strict):
    max_updates: PositiveInt | None = None
    gradient_accumulation_steps: PositiveInt
    learning_rate: PositiveFloat
    weight_decay: NonnegativeFloat
    grad_clip: PositiveFloat
    scheduler: Literal["constant", "linear"]
    warmup_updates: NonnegativeInt = 0
    checkpoint_every_updates: PositiveInt
    memory: Memory = Field(default_factory=Memory)
    supervision: Supervision = Field(default_factory=Supervision)
    checkpoint_policy: Literal["layer", "selective_mlp", "layer_group"] = "layer"
    checkpoint_group_layers: PositiveInt = 4

    @model_validator(mode="after")
    def check_warmup(self):
        if self.max_updates is not None and self.warmup_updates > self.max_updates:
            raise ValueError("training.warmup_updates cannot exceed max_updates")
        return self


class Validation(Strict):
    fixture_id: Literal["causal-text-smoke-v1"]
    max_sequence_length: Annotated[int, Field(ge=8, le=262144)]
    stop_after_update: PositiveInt | None
    skip_checkpoint_export: bool = False
    capacity_microsteps: PositiveInt | None = None


class Algorithm(Strict):
    name: Literal["offline_grpo_k3_v1", "online_bootstrap_grpo_v1", "offline_baseline_grpo_v1", "key_step_grpo_v1"]
    dataset_root: str | None = None
    dataset_id: str | None = None
    require_data_ready: Literal[True] = True
    group_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_binding(self):
        if self.name == "offline_grpo_k3_v1":
            if self.dataset_id is None or self.dataset_root is None:
                raise ValueError("offline GRPO requires dataset_root and dataset_id")
            identifier(self.dataset_id)
            if not self.dataset_root.strip():
                raise ValueError("dataset_root must be nonempty")
        elif self.dataset_root is not None or self.dataset_id is not None:
            raise ValueError("online bootstrap does not use an offline dataset binding")
        if len(self.group_ids) != len(set(self.group_ids)):
            raise ValueError("Duplicate selected full-policy parent ID")
        for group_id in self.group_ids:
            identifier(group_id)
        return self


class OnlineDyconAdvantage(Strict):
    advantage_policy: Literal["historical_topk_zero_sum_v1", "consensus_top_half_zero_sum_v1",
                              "consensus_top_half_binary_v1"] = "consensus_top_half_binary_v1"
    top_k: PositiveInt | None = None
    top_k_fraction: Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)] | None = 0.5
    score_scale_floor: PositiveFloat = 0.1
    boundary_tie_sigma: NonnegativeFloat = 0.0


class OnlineBootstrap(Strict):
    """Online rollout/training controls kept separate from the offline contract."""
    tasks: list[str]
    initial_estimator: str
    n: PositiveInt = 4
    m: PositiveInt = 8
    epochs: PositiveInt = 1
    branch_count: Annotated[int, Field(ge=2, le=32)] = 2
    dycon_advantage: OnlineDyconAdvantage = Field(default_factory=OnlineDyconAdvantage)
    baseline_training_mode: Literal["agent_step", "prefix_trace"] = "agent_step"
    max_trace_input_tokens: PositiveInt = 32768
    baseline_failure_reward: Annotated[float, Field(lt=0, allow_inf_nan=False)] | None = None
    verifier_error_retries: NonnegativeInt | None = None
    attribution_every: int = Field(default=0, ge=0)
    coverage_window: PositiveInt = 10
    limits_exceeded_target: int = Field(default=0, ge=0)
    reasoning_loop_target: int = Field(default=0, ge=0)
    dycon_weight: NonnegativeFloat = 0.5
    baseline_weight: NonnegativeFloat = 0.5
    shuffle_seed: Annotated[int, Field(ge=0, lt=2**32)] = 42
    max_inflight: PositiveInt = 1
    dycon_candidate_portion: PositiveInt = 1
    startup_order: Literal["longest_estimated_first"] = "longest_estimated_first"
    request_admission: Literal["round_robin_by_trajectory"] = "round_robin_by_trajectory"
    feature_family: Annotated[str, Field(min_length=1)] = "same_base_cross_version_v1"
    estimator_capacity: PositiveInt | None = None
    estimator_tie_seed: Annotated[int, Field(ge=0, lt=2**32)] = 42
    campaign_id: str | None = None
    rollout_manifest: str | None = None
    rollout_endpoint: str | None = None
    rollout_timeout_seconds: PositiveFloat = 120.0
    rollout_gpus: list[NonnegativeInt] | None = None
    state_path: str | None = None
    estimator_store: str | None = None
    kl_beta: NonnegativeFloat = 0.02
    clip_epsilon: PositiveFloat = 0.1
    k3_cap: PositiveFloat | None = None

    @model_validator(mode="after")
    def check_online(self):
        from RL.grpo.advantage import advantage_settings, compute_advantages
        compute_advantages(list(range(self.branch_count)), retained=[True] * self.branch_count,
                           **advantage_settings(self.dycon_advantage))
        if not self.tasks or len(set(self.tasks)) != len(self.tasks):
            raise ValueError("online_bootstrap.tasks must be non-empty and unique")
        if not self.initial_estimator.strip():
            raise ValueError("online_bootstrap.initial_estimator must be nonempty")
        if self.dycon_weight == 0 and self.baseline_weight == 0:
            raise ValueError("online bootstrap source weights cannot both be zero")
        if self.estimator_capacity is not None and self.estimator_capacity < 1:
            raise ValueError("estimator_capacity must be positive")
        if self.rollout_manifest is not None and self.rollout_endpoint is not None:
            raise ValueError("configure exactly one of rollout_manifest or rollout_endpoint")
        if self.rollout_endpoint is not None and not self.rollout_endpoint.startswith(("http://", "https://")):
            raise ValueError("rollout_endpoint must be an http(s) URL")
        if self.rollout_gpus is not None:
            if not self.rollout_gpus or len(set(self.rollout_gpus)) != len(self.rollout_gpus):
                raise ValueError("rollout_gpus must be non-empty and unique")
        return self


class ProbabilityArtifact(Strict):
    scope: Literal["rl-replay", "rl-probability"]
    root: str
    id: str

    @model_validator(mode="after")
    def check_identity(self):
        identifier(self.id)
        path = Path(self.root)
        if not path.is_absolute() or ".." in path.parts or path == Path(path.anchor):
            raise ValueError("Probability artifact root must be an explicit absolute directory")
        return self


class ModelForwardCache(Strict):
    source: Literal["model_forward"] = "model_forward"


class ArtifactReferenceCache(Strict):
    source: Literal["probability_artifact"]
    artifact: ProbabilityArtifact
    dtype_compatibility: Literal["same_dtype", "fp16_source_bf16_training"]
    initial_diagnostic_branches: NonnegativeInt = 0


class DatasetReferenceCache(Strict):
    source: Literal["dataset_probability"]
    stream: Annotated[str, Field(min_length=1)]
    dtype_compatibility: Literal["same_dtype", "fp16_source_bf16_training"]
    initial_diagnostic_branches: NonnegativeInt = 0


ReferenceCache = Annotated[ModelForwardCache | ArtifactReferenceCache | DatasetReferenceCache,
                           Field(discriminator="source")]


class PrefixReuse(Strict):
    mode: Literal["disabled", "boundary_grad"] = "disabled"


class RatioGuard(Strict):
    enabled: bool = False
    threshold: Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)] = 1e-3


class TokenDiagnostics(Strict):
    enabled: bool = False
    compare_full_branch: bool = False
    compare_base: bool = False
    k3_threshold: PositiveFloat = 10.0
    max_tokens_per_branch: Annotated[int, Field(ge=1, le=32)] = 8
    context_tokens: Annotated[int, Field(ge=0, le=32)] = 12


class Grpo(Strict):
    token_diagnostics: TokenDiagnostics = Field(default_factory=TokenDiagnostics)
    ratio_guard: RatioGuard = Field(default_factory=RatioGuard)
    prefix_reuse: PrefixReuse = Field(default_factory=PrefixReuse)
    advantage_policy: Literal[
        "historical_topk_zero_sum_v1", "consensus_top_half_zero_sum_v1",
        "consensus_top_half_binary_v1", "same_action_top_half_v1",
    ] = "historical_topk_zero_sum_v1"
    group_batch_size: PositiveInt = 4
    parallel_branch_chunk_size: Literal[16] | None = None
    parallel_branch_schedule: Literal["distinct_parent_two_pass_v1"] | None = None
    branch_partition_seed: Annotated[int, Field(ge=0, lt=2**32)] = 42
    max_epochs: Literal[1] = 1
    shuffle_seed: Annotated[int, Field(ge=0, lt=2**32)] = 42
    shuffle_algorithm: Literal["stable_random_v1", "prefix_length_pool128_v1"] = "prefix_length_pool128_v1"
    top_k: PositiveInt | None = 4
    top_k_fraction: Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)] | None = None
    score_scale_floor: PositiveFloat = 0.1
    boundary_tie_sigma: NonnegativeFloat = 0.05
    clip_epsilon: Literal[0.1] = 0.1
    kl_beta: NonnegativeFloat = 0.02
    k3_cap: Annotated[float, Field(gt=0, le=3.4028234663852886e38, allow_inf_nan=False)] | None = None
    reference: Literal["initial_policy"] = "initial_policy"
    probability_mode: Literal["raw_t1"] = "raw_t1"
    reference_cache: ReferenceCache = Field(default_factory=ModelForwardCache)

    @model_validator(mode="after")
    def check_top_k(self):
        if self.shuffle_algorithm == "prefix_length_pool128_v1" and self.group_batch_size > 128:
            raise ValueError("prefix_length_pool128_v1 requires group_batch_size <=128")
        if (self.top_k is None) == (self.top_k_fraction is None):
            raise ValueError("Exactly one of grpo.top_k and grpo.top_k_fraction is required")
        if self.advantage_policy in CONSENSUS_ADVANTAGE_POLICIES and (
                self.top_k is not None or self.top_k_fraction != 0.5 or self.boundary_tie_sigma != 0):
            raise ValueError("Consensus top-half requires top_k=null, top_k_fraction=0.5 and boundary_tie_sigma=0")
        if self.advantage_policy == "same_action_top_half_v1":
            if self.top_k is not None or self.top_k_fraction != 0.5 or self.boundary_tie_sigma != 0:
                raise ValueError("Same-action top-half requires top_k=null, top_k_fraction=0.5 and boundary_tie_sigma=0")
            if self.parallel_branch_chunk_size is not None or self.parallel_branch_schedule is not None:
                raise ValueError("Same-action groups do not support distinct_parent_two_pass_v1")
        return self


class Preflight(Strict):
    verify_identity: bool = False
    audit_native_tokens: bool = False
    validate_dataset: bool = False
    verify_probabilities: bool = False
    verify_trajectory_integrity: bool = False
    verify_checkpoint: bool = False
    check_resources: bool = False
    verify_model_state: bool = False
    run_diagnostics: bool = False


class PreparedBinding(Strict):
    id: str
    root: str
    manifest_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    receipt_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]

    @model_validator(mode="after")
    def check_id(self):
        identifier(self.id)
        return self


class OfflineBaseline(Strict):
    epochs: PositiveInt = 1
    dataset: str
    advantage_mode: Literal["direct", "task_grpo"] = "direct"
    task_grpo_normalize_std: bool = True
    task_schedule: Literal["stable_hash_v1", "prefix_length_pool128_v1"] = "stable_hash_v1"
    trace_schedule: Literal["ordinal_mod_v1", "length_lpt_v1"] = "ordinal_mod_v1"
    loop_reward: Annotated[float, Field(lt=0, allow_inf_nan=False)] = -2.0
    limits_exceeded_reward: Annotated[float, Field(lt=0, allow_inf_nan=False)] = -2.0
    seed: int = 0
    tasks_per_update: PositiveInt = 4
    trajectories_per_task: PositiveInt = 8
    attribution_every: int = Field(default=0, ge=0)
    coverage_window: PositiveInt = 10
    limits_exceeded_target: int = Field(default=0, ge=0)
    reasoning_loop_target: int = Field(default=0, ge=0)
    dycon_weight: NonnegativeFloat = 0.5
    baseline_weight: NonnegativeFloat = 0.5
    kl_beta: NonnegativeFloat = 0.02
    clip_epsilon: Annotated[float, Field(gt=0, lt=1)] = 0.1
    k3_cap: PositiveFloat | None = None
    max_trace_input_tokens: PositiveInt | None = 32768
    max_trace_completion_tokens: PositiveInt | None = None


class KeySteps(Strict):
    dataset: str
    epochs: PositiveInt = 1
    groups_per_update: PositiveInt = 1
    seed: int = 0
    kl_beta: NonnegativeFloat = 0.02
    clip_epsilon: Annotated[float, Field(gt=0, lt=1)] = 0.1
    k3_cap: PositiveFloat | None = None
    max_trace_input_tokens: PositiveInt | None = 32768
    max_trace_completion_tokens: PositiveInt | None = None


class KLObjective(Strict):
    computation: Literal["legacy", "recompute"] = "legacy"
    beta: NonnegativeFloat = 0.02
    k3_cap: Annotated[float, Field(gt=0, le=3.4028234663852886e38, allow_inf_nan=False)] | None = None


class PPOObjective(Strict):
    clip_epsilon: Annotated[float, Field(gt=0, lt=1)] = 0.1


class PolicyObjective(Strict):
    kl: KLObjective = Field(default_factory=KLObjective)
    ppo: PPOObjective = Field(default_factory=PPOObjective)


def _resolve_policy_objective(raw):
    """Project shared settings into the historical execution contracts."""
    if not isinstance(raw, dict):
        return raw
    raw = dict(raw)
    algorithm = (raw.get("algorithm") or {}).get("name")
    objective = raw.get("objective")
    active = {
        "offline_grpo_k3_v1": ("grpo", "offline_baseline"),
        "offline_baseline_grpo_v1": ("offline_baseline",),
        "key_step_grpo_v1": ("key_steps",),
        "online_bootstrap_grpo_v1": ("online_bootstrap",),
    }.get(algorithm, ())
    blocks = {key: dict(raw[key]) for key in active if isinstance(raw.get(key), dict)}
    if not blocks:
        if objective is not None:
            raise ValueError("objective requires an RL algorithm configuration")
        return raw
    common = PolicyObjective.model_validate(objective if objective is not None else {})
    effective = {"kl": {"computation": common.kl.computation}, "ppo": {}}
    for section, field, legacy in (("kl", "beta", "kl_beta"), ("kl", "k3_cap", "k3_cap"),
                                   ("ppo", "clip_epsilon", "clip_epsilon")):
        settings = getattr(common, section)
        candidates = {key: block[legacy] for key, block in blocks.items() if legacy in block}
        if field in settings.model_fields_set:
            resolved = getattr(settings, field)
            candidates["objective." + section] = resolved
        else:
            if objective is None:
                # An omitted legacy field had its own default in every mode.
                candidates = {key: block.get(legacy, getattr(settings, field)) for key, block in blocks.items()}
            resolved = next(iter(candidates.values()), getattr(settings, field))
        for value in candidates.values():
            type(settings).model_validate({field: value})
        if any(value != resolved for value in candidates.values()):
            raise ValueError(f"Conflicting {legacy} settings: {candidates}")
        effective[section][field] = resolved
        for block in blocks.values():
            block[legacy] = resolved
    if algorithm == "offline_baseline_grpo_v1" and "offline_baseline" in blocks:
        blocks["offline_baseline"].setdefault("dycon_weight", 0.0)
    if "online_bootstrap" in blocks:
        for field, default in (("coverage_window", 10), ("limits_exceeded_target", 0), ("reasoning_loop_target", 0)):
            if field in blocks["online_bootstrap"] and blocks["online_bootstrap"][field] != default:
                raise ValueError(f"online_bootstrap.{field} is only supported by offline baseline sampling")
    raw.update(blocks)
    raw["objective"] = effective
    return raw


def _infer_training_mode(algorithm, offline_baseline, online_bootstrap):
    if algorithm is None:
        return None
    if algorithm.name == "online_bootstrap_grpo_v1":
        if (online_bootstrap is not None and online_bootstrap.dycon_weight > 0
                and online_bootstrap.baseline_weight > 0):
            return "online_mixed"
        return None
    if algorithm.name == "offline_baseline_grpo_v1":
        if (offline_baseline is not None and offline_baseline.dycon_weight == 0
                and offline_baseline.baseline_weight > 0):
            return "offline_baseline_only"
        return None
    if algorithm.name == "offline_grpo_k3_v1":
        if offline_baseline is None:
            return "offline_dycon_only"
        dycon_weight = offline_baseline.dycon_weight
        baseline_weight = offline_baseline.baseline_weight
        if dycon_weight > 0 and baseline_weight > 0:
            return "offline_mixed"
        if dycon_weight > 0 and baseline_weight == 0:
            return "offline_dycon_only"
        if dycon_weight == 0 and baseline_weight > 0:
            return "offline_baseline_only"
    return None


class Config(Strict):
    schema_version: Literal[1, 2]
    training_mode: Literal["offline_baseline_only", "offline_dycon_only", "offline_mixed", "online_mixed"] | None = None
    run: Run
    model: Model
    lora: Lora | None = None
    tuning: "Tuning | None" = None
    execution: "Execution | None" = None
    optimizer: "Optimizer | None" = None
    runtime: Runtime
    training: Training
    validation: Validation
    algorithm: Algorithm | None = None
    grpo: Grpo | None = None
    online_bootstrap: OnlineBootstrap | None = None
    preflight: Preflight = Field(default_factory=Preflight)
    prepared_data: PreparedBinding | None = None
    offline_baseline: OfflineBaseline | None = None
    objective: PolicyObjective | None = None
    key_steps: KeySteps | None = None

    @model_validator(mode="before")
    @classmethod
    def resolve_policy_objective(cls, raw):
        return _resolve_policy_objective(raw)

    @model_validator(mode="after")
    def check_stop(self):
        full = self.tuning is not None and self.tuning.mode == "full"
        if full and self.objective is not None and self.objective.kl.computation == "recompute":
            raise ValueError("Frozen KL recomputation currently requires LoRA; full-policy needs a separate frozen model")
        online = self.algorithm is not None and self.algorithm.name == "online_bootstrap_grpo_v1"
        baseline = self.algorithm is not None and self.algorithm.name == "offline_baseline_grpo_v1"
        key_step = self.algorithm is not None and self.algorithm.name == "key_step_grpo_v1"
        inferred_mode = _infer_training_mode(self.algorithm, self.offline_baseline, self.online_bootstrap)
        if self.training_mode is None:
            self.training_mode = inferred_mode
        elif self.training_mode != inferred_mode:
            raise ValueError(f"training_mode={self.training_mode} conflicts with configured algorithm/data blocks; expected {inferred_mode}")
        if self.training_mode == "offline_mixed" and self.grpo is None:
            raise ValueError("offline_mixed requires DyCon GRPO and positive offline baseline and DyCon weights")
        if self.training_mode == "online_mixed" and self.online_bootstrap is None:
            raise ValueError("online_mixed requires positive online DyCon and baseline weights")
        if key_step != (self.key_steps is not None):
            raise ValueError("key_step_grpo_v1 requires only its explicit key_steps block")
        if key_step:
            if (full or self.lora is None or self.grpo is not None or self.offline_baseline is not None
                    or self.prepared_data is not None or self.run.start.mode not in {"fresh","resume","warm_start"}
                    or self.runtime.topology_policy != "exact" or self.algorithm.group_ids
                    or self.run.start.config_migration is not None
                    or self.training.gradient_accumulation_steps != 1 or self.training.supervision.mode != "labels"):
                raise ValueError("Key-step groups require LoRA, exact topology, labels, accumulation=1 and fresh/resume/warm_start")
        if self.run.start.extend_baseline_epochs and not baseline:
            raise ValueError("extend_baseline_epochs requires baseline-only training")
        if not online and self.online_bootstrap is not None:
            raise ValueError("online_bootstrap requires algorithm.name=online_bootstrap_grpo_v1")
        mixed = (self.grpo is not None and self.offline_baseline is not None and not full and not online)
        if self.training.memory.shared_trace_host_budget_gib is not None and not (baseline or key_step or mixed):
            raise ValueError("Shared trace host admission requires baseline, key-step or mixed offline LoRA training")
        if baseline and (self.offline_baseline is None or self.offline_baseline.dycon_weight != 0 or self.offline_baseline.baseline_weight <= 0):
            raise ValueError("baseline-only algorithm requires dycon_weight=0 and baseline_weight>0")
        if baseline and (self.grpo is not None or self.prepared_data is not None
                         or self.run.start.mode not in {"fresh", "resume", "warm_start"}):
            raise ValueError("baseline-only uses no DyCon grpo/prepared_data and supports fresh/resume/warm_start")
        if self.offline_baseline is not None:
            mixed = self.offline_baseline
            if full or online or (self.grpo is None and not baseline) or self.run.start.mode == "append_resume":
                raise ValueError("offline_baseline requires offline LoRA GRPO without append_resume")
            if not math.isfinite(mixed.dycon_weight + mixed.baseline_weight) or not (mixed.dycon_weight + mixed.baseline_weight):
                raise ValueError("offline baseline source weights must be finite with positive sum")
        if online:
            if self.schema_version != 2 or self.tuning is None or self.tuning.mode != "lora" or self.lora is None:
                raise ValueError("online bootstrap currently requires schema 2 LoRA")
            if self.online_bootstrap is None:
                raise ValueError("online_bootstrap configuration is required")
            expected_updates = math.ceil(len(self.online_bootstrap.tasks) / self.online_bootstrap.n) * self.online_bootstrap.epochs
            if self.training.max_updates is None:
                self.training.max_updates = expected_updates
            if self.training.warmup_updates > expected_updates:
                raise ValueError("training.warmup_updates cannot exceed the online schedule")
            if self.training.max_updates != expected_updates:
                raise ValueError("training.max_updates must equal online epochs * task batches")
            if self.validation.stop_after_update is not None and self.validation.stop_after_update >= expected_updates:
                raise ValueError("stop_after_update must precede the complete online schedule target")
            if self.grpo is not None or self.prepared_data is not None:
                raise ValueError("online bootstrap does not use offline grpo/prepared_data")
            if self.online_bootstrap.rollout_gpus is not None and set(self.runtime.gpus or [self.runtime.gpu]) & set(self.online_bootstrap.rollout_gpus):
                raise ValueError("rollout_gpus must not overlap the online trainer GPU")
            if self.training.gradient_accumulation_steps != 1 or self.training.supervision.mode != "labels":
                raise ValueError("online bootstrap requires labels and gradient_accumulation_steps=1")
            return self
        if self.run.start.optimizer_backend_migration is not None and (
                not full or self.run.start.mode != "resume" or
                self.training.memory.adam_moment_offload.mode != "memory_pressure"):
            raise ValueError("Optimizer backend migration requires full/FSDP2 resume into streamed AdamW")
        if self.training.memory.adam_moment_offload.mode != "disabled" and not full:
            raise ValueError("Adam moment offload is currently integrated only with full/FSDP2")
        if self.validation.skip_checkpoint_export and (not full or self.validation.stop_after_update is None):
            raise ValueError("No-export validation requires full/FSDP2 and an explicit stop_after_update")
        if self.validation.capacity_microsteps is not None and (
                not full or not self.validation.skip_checkpoint_export
                or self.training.memory.adam_moment_offload.mode == "disabled"):
            raise ValueError("Capacity microsteps require full/FSDP2 streamed Adam and no-export validation")
        if self.run.start.config_migration is not None and (
                full or self.run.start.mode != "resume" or self.algorithm is None):
            raise ValueError("Config migration requires complete-checkpoint LoRA GRPO resume")
        if self.algorithm and self.algorithm.name == "offline_grpo_k3_v1" and self.algorithm.group_ids and not full:
            raise ValueError("Explicit algorithm.group_ids currently requires full-policy prepared training")
        if self.schema_version == 1:
            if self.lora is None or any(v is not None for v in (self.tuning, self.execution, self.optimizer)):
                raise ValueError("schema 1 requires LoRA and forbids schema 2 fields")
        elif self.tuning is None:
            raise ValueError("schema 2 requires an explicit tuning mode")
        elif full:
            if self.lora is not None or self.execution is None or self.optimizer is None:
                raise ValueError("full requires execution/optimizer and forbids LoRA fields")
            if self.algorithm is None or self.grpo is None:
                raise ValueError("full requires offline GRPO")
            if self.runtime.bf16_allow_reduced_precision_reduction or not self.runtime.bf16_allow_split_k:
                raise ValueError("FSDP2 milestone fixes BF16 numerics: reduced_precision_reduction=false, split_k=true")
            if (self.runtime.topology_policy != "exact" or self.runtime.data_preparation_async
                    or self.run.start.mode == "append_resume"):
                raise ValueError("FSDP2 requires exact topology, prepared data and no append_resume")
            split = self.grpo.parallel_branch_chunk_size is not None
            if not split and (self.grpo.prefix_reuse.mode != "disabled"
                    or self.grpo.parallel_branch_schedule is not None):
                raise ValueError("FSDP2 requires complete branches and disabled prefix reuse")
            if split and (self.grpo.prefix_reuse.mode != "disabled"
                    or len(self.runtime.gpus or []) not in {2, 4, 8}
                    or self.grpo.group_batch_size != 8):
                raise ValueError("Full FSDP2 8x16 requires 2/4/8 GPUs, 8 parents per update and disabled prefix reuse")
            memory = self.training.memory
            if (memory.oom_retry.enabled or memory.mlp_chunk_tokens
                    or self.training.checkpoint_policy != "layer"):
                raise ValueError("FSDP2 requires layer checkpointing, no retry/MLP chunking")
            if memory.activation_offload != "none" and not memory.host_offload.enabled:
                raise ValueError("Full activation offload requires managed host_offload.enabled")
            if self.validation.max_sequence_length > 2048 and not memory.host_offload.enabled:
                raise ValueError("Full length >2048 requires managed host offload; capacity remains unverified")
            if self.grpo.token_diagnostics.compare_base or self.grpo.token_diagnostics.compare_full_branch:
                raise ValueError("FSDP2 token diagnostics cannot run adapter/base comparison forwards")
            if self.run.start.mode == "warm_start" and self.grpo.reference_cache.source != "model_forward":
                raise ValueError("full warm_start builds a new model-forward anchor")
        elif self.lora is None or self.execution is not None or self.optimizer is not None:
            raise ValueError("schema 2 LoRA requires lora and uses the existing execution/optimizer")
        if self.runtime.gpus and len(self.runtime.gpus) > 1 and self.algorithm is None:
            raise ValueError("Multi-GPU training currently requires offline GRPO")
        if self.run.start.mode == "append_resume" and self.algorithm is None:
            raise ValueError("append_resume requires offline GRPO")
        if self.prepared_data is not None and self.algorithm is None:
            raise ValueError("prepared_data requires offline GRPO")
        if self.training.max_updates is None:
            if not (baseline or key_step):
                raise ValueError("training.max_updates is required for this training mode")
            if key_step:
                from RL.key_steps import schedule
            else:
                from RL.offline_baseline import schedule
            self.training.max_updates = schedule(self)["max_updates"]
            if self.training.warmup_updates > self.training.max_updates:
                raise ValueError("training.warmup_updates cannot exceed the baseline schedule")
        stop = self.validation.stop_after_update
        if stop is not None and stop >= self.training.max_updates:
            raise ValueError("stop_after_update must precede the complete schedule target")
        memory = self.training.memory
        if (memory.activation_offload in {"auto", "memory_pressure"} or memory.oom_retry.enabled) and self.algorithm is None:
            raise ValueError("Adaptive offload and OOM retry currently require offline GRPO")
        if memory.oom_retry.enabled and self.training.checkpoint_policy not in {"layer", "layer_group"}:
            raise ValueError("OOM retry requires checkpoint boundary offload capability")
        if self.training.supervision.mode != "labels" and not memory.loss_chunk_tokens:
            raise ValueError("Sparse supervision requires loss_chunk_tokens > 0 before vocabulary projection")
        if self.lora is not None and self.lora.dropout != 0:
            raise ValueError("Only dropout=0 is supported; chunk recomputation needs reproducible RNG")
        if self.training.checkpoint_policy == "selective_mlp" and not memory.mlp_chunk_tokens:
            raise ValueError("selective_mlp requires mlp_chunk_tokens > 0")
        if memory.activation_offload != "none" and self.training.checkpoint_policy not in {"layer", "layer_group"}:
            raise ValueError("checkpoint_boundary offload requires layer checkpointing")
        if self.algorithm is not None and self.algorithm.name == "offline_grpo_k3_v1" and self.grpo is None:
            raise ValueError("GRPO algorithm requires a grpo configuration")
        if self.grpo is not None and (self.algorithm is None or self.algorithm.name != "offline_grpo_k3_v1"):
            raise ValueError("grpo configuration requires algorithm.name=offline_grpo_k3_v1")
        if self.grpo and (self.training.supervision.mode != "labels"
                          or self.training.gradient_accumulation_steps != 1):
            raise ValueError("GRPO uses all native targets and group_batch_size; require labels and accumulation=1")
        if self.validation.max_sequence_length > 2048:
            if not (memory.loss_chunk_tokens and memory.exact_length and memory.attention_policy == "flash_only"):
                raise ValueError("Long sequences require chunked CE, exact-length batches and flash_only attention")
        if self.model.dtype == "float32":
            if self.validation.max_sequence_length > 2048 or memory.attention_policy == "flash_only":
                raise ValueError("FP32 currently supports length <=2048 and attention_policy=auto; Flash requires BF16")
            if self.grpo and self.grpo.reference_cache.source != "model_forward":
                raise ValueError("FP32 requires a model_forward anchor; external probability precision is not validated")
        if self.model.gdn_backend == "fla_chunk" and self.model.dtype != "bfloat16":
            raise ValueError("fla_chunk requires a BF16 model")
        if self.grpo:
            if self.grpo.advantage_policy == "same_action_top_half_v1" and self.run.start.mode == "append_resume":
                raise ValueError("Same-action groups do not support append_resume")
            split = self.grpo.parallel_branch_chunk_size is not None
            protocol = self.grpo.parallel_branch_schedule is not None
            count = len(self.runtime.gpus or [self.runtime.gpu])
            if split != protocol:
                raise ValueError("8x16 requires both parallel_branch_chunk_size=16 and distinct_parent_two_pass_v1")
            portable = self.runtime.topology_policy == "preserve_updates"
            portable_modes = {"fresh", "resume"}
            if self.grpo.advantage_policy == "same_action_top_half_v1":
                portable_modes.add("warm_start")
            if portable and (count not in {2, 4, 8} or self.run.start.mode not in portable_modes):
                raise ValueError("preserve_updates requires 2/4/8 GPUs and a supported start mode: "
                                 + ", ".join(sorted(portable_modes)))
            if count == 8 and not split and not portable and not full:
                if self.grpo.advantage_policy == "same_action_top_half_v1":
                    raise ValueError("8-GPU LoRA same-action groups require runtime.topology_policy=preserve_updates")
                raise ValueError("8 GPUs require the explicit distinct-parent 8x16 execution protocol")
            required_prefix = "disabled" if full else "boundary_grad"
            if split and ((count not in {2, 4, 8} if portable or full else count != 8) or self.runtime.gpus is None
                          or self.grpo.group_batch_size != 8
                          or self.grpo.prefix_reuse.mode != required_prefix):
                expected = "disabled prefix reuse" if full else "boundary_grad"
                raise ValueError(f"8x16 requires the supported topology, group_batch_size=8 and {expected}")
            if split and self.run.start.mode == "append_resume":
                raise ValueError("8x16 supports exact resume; append_resume execution schedules are not supported")
        elif self.runtime.topology_policy != "exact":
            raise ValueError("preserve_updates requires offline GRPO")
        if self.grpo and self.grpo.prefix_reuse.mode == "boundary_grad":
            if self.training.checkpoint_policy != "layer":
                raise ValueError("boundary_grad requires layer checkpointing")
        return self


class Tuning(Strict):
    mode: Literal["lora", "full"]
    scope: Literal["language_model"] = "language_model"
    freeze_vision: Literal[True] = True


class Execution(Strict):
    backend: Literal["fsdp2"]
    sharding: Literal["full_shard"]
    topology_policy: Literal["exact"]
    checkpoint_format: Literal["rl-full-checkpoint-v1"] = "rl-full-checkpoint-v1"
    parameter_dtype: Literal["float32"] = "float32"
    reduce_dtype: Literal["float32"] = "float32"


class Optimizer(Strict):
    name: Literal["adamw"]
    master_weights_dtype: Literal["float32"]
    states_dtype: Literal["float32"]
    weight_decay_policy: Literal["exclude_norm_bias_embedding_v1"] = "exclude_norm_bias_embedding_v1"


Config.model_rebuild()


def is_full(config):
    return config.tuning is not None and config.tuning.mode == "full"


class UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str) or key in result:
            raise ValueError(f"Duplicate or non-string YAML key: {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def absolute(root, value):
    path = Path(value).expanduser()
    if not value.strip() or ".." in path.parts:
        raise ValueError("Paths must be nonempty and must not contain '..'")
    return (path if path.is_absolute() else Path(root) / path).resolve()


def attempt_directory(config):
    root = Path(config.runtime.output_root).resolve()
    if root == Path(root.anchor):
        raise ValueError("Output root must not be the filesystem root")
    directory = root / "RL/checkpoints" / identifier(config.run.attempt_id)
    if directory.resolve() != directory or not directory.is_relative_to(root):
        raise ValueError("LoRA output path crosses a symlink or escapes its storage root")
    return directory


def online_training_defaults(raw, project_root):
    """Apply accepted numerics only to new online campaigns, never legacy resumes."""
    import copy
    if not isinstance(raw, dict) or (raw.get("algorithm") or {}).get("name") != "online_bootstrap_grpo_v1":
        return raw
    options = raw.get("online_bootstrap")
    if not isinstance(options, dict):
        return raw
    state = options.get("state_path")
    if state:
        state = absolute(project_root, state)
        binding = state.with_name(state.name + ".campaign.json")
        if binding.exists():
            import json
            frozen = json.loads(binding.read_text(encoding="utf-8"))["contract"]
            value = copy.deepcopy(raw)
            for key in ("baseline_training_mode", "max_trace_input_tokens", "baseline_failure_reward", "verifier_error_retries"):
                if key in frozen["options"]:
                    value["online_bootstrap"].setdefault(key, frozen["options"][key])
            for key, setting in frozen.get("numerics", {}).items():
                runtime = value.setdefault("runtime", {})
                if key in runtime and runtime[key] != setting:
                    raise ValueError("online campaign numerics differ from frozen configuration: " + key)
                runtime.setdefault(key, setting)
            return value
        if state.exists():
            return raw
    if ((raw.get("run") or {}).get("start") or {}).get("mode") != "fresh":
        return raw
    # An existing attempt must be resumed with its frozen configuration.
    attempt_id = (raw.get("run") or {}).get("attempt_id")
    output = (raw.get("runtime") or {}).get("output_root")
    if output and attempt_id and (absolute(project_root, output) / "RL/checkpoints" / attempt_id).exists():
        return raw
    value = copy.deepcopy(raw)
    options = value["online_bootstrap"]
    options.setdefault("baseline_failure_reward", -3.0)
    options.setdefault("verifier_error_retries", 3)
    options.setdefault("baseline_training_mode", "prefix_trace")
    if options["baseline_training_mode"] == "prefix_trace":
        runtime = value.setdefault("runtime", {})
        runtime.setdefault("bf16_allow_reduced_precision_reduction", False)
        runtime.setdefault("bf16_allow_split_k", False)
    return value


def load(path, project_root):
    source = absolute(project_root, str(path))
    raw = yaml.load(source.read_text(encoding="utf-8"), Loader=UniqueLoader)
    raw = online_training_defaults(raw, project_root)
    if isinstance(raw, dict) and (raw.get("algorithm") or {}).get("name") == "offline_baseline_grpo_v1":
        baseline = raw.get("offline_baseline")
        if isinstance(baseline, dict) and isinstance(baseline.get("dataset"), str):
            baseline["dataset"] = str(absolute(project_root, baseline["dataset"]))
    if isinstance(raw,dict) and isinstance(raw.get("key_steps"),dict) and isinstance(raw["key_steps"].get("dataset"),str):
        raw["key_steps"]["dataset"]=str(absolute(project_root,raw["key_steps"]["dataset"]))
    config = Config.model_validate(raw)
    config.model.path = str(absolute(project_root, config.model.path))
    config.runtime.output_root = str(absolute(project_root, config.runtime.output_root))
    if config.algorithm is not None and config.algorithm.dataset_root is not None:
        config.algorithm.dataset_root = str(absolute(project_root, config.algorithm.dataset_root))
    if config.online_bootstrap is not None:
        online = config.online_bootstrap
        if not Path(online.initial_estimator).is_absolute():
            online.initial_estimator = str(absolute(project_root, online.initial_estimator))
        for field_name in ("rollout_manifest", "state_path", "estimator_store"):
            value = getattr(online, field_name)
            if value is not None and not Path(value).is_absolute():
                setattr(online, field_name, str(absolute(project_root, value)))
    if config.run.start.checkpoint is not None:
        checkpoint = absolute(project_root, config.run.start.checkpoint)
        if not checkpoint.is_dir():
            raise ValueError("Start checkpoint/adapter directory does not exist")
        config.run.start.checkpoint = str(checkpoint)
    if config.run.start.extension_manifest is not None:
        config.run.start.extension_manifest = str(absolute(project_root, config.run.start.extension_manifest))
    if config.prepared_data is not None:
        config.prepared_data.root = str(absolute(project_root, config.prepared_data.root))
    if config.offline_baseline is not None:
        config.offline_baseline.dataset = str(absolute(project_root, config.offline_baseline.dataset))
    attempt_directory(config)
    return config, source


def schedule_contract(config):
    """Only attempt metadata, device/storage, start and pause controls may differ on resume."""
    contract = {
        "schema_version": config.schema_version,
        "preflight": config.preflight.model_dump(),
        "seed": config.run.seed,
        "model": config.model.model_dump(exclude={"path"}),
        **({"lora": config.lora.model_dump()} if config.lora is not None else {}),
        "training": {**config.training.model_dump(), "memory": memory_contract(config.training.memory)},
        "validation": config.validation.model_dump(exclude={"stop_after_update", "skip_checkpoint_export", "capacity_microsteps"}),
    }
    if config.objective is not None and config.objective.kl.computation != "legacy":
        contract["kl_reference"] = {"policy": "initial_policy", "computation": config.objective.kl.computation}
    if config.training.warmup_updates == 0:
        contract["training"].pop("warmup_updates", None)
    if config.schema_version == 2:
        contract["tuning"] = config.tuning.model_dump()
        if is_full(config):
            contract.update(execution=config.execution.model_dump(), optimizer=config.optimizer.model_dump())
    if config.algorithm:
        contract.update(algorithm=config.algorithm.model_dump(exclude_none=True))
        if config.algorithm.name == "online_bootstrap_grpo_v1":
            contract["online_bootstrap"] = config.online_bootstrap.model_dump()
            return contract
        if config.algorithm.name == "key_step_grpo_v1":
            contract["key_steps"] = config.key_steps.model_dump()
            return contract
        contract["grpo"] = config.grpo.model_dump(exclude={"reference_cache", "token_diagnostics"})
        if config.grpo.parallel_branch_chunk_size is None:
            for key in ("parallel_branch_chunk_size", "parallel_branch_schedule", "branch_partition_seed"):
                contract["grpo"].pop(key, None)
        # The immutable prepared segment binds the shuffle algorithm and order.
        # Preserve compatibility with previously sealed schedules.
        contract["grpo"].pop("shuffle_algorithm", None)
        if not config.grpo.ratio_guard.enabled:
            contract["grpo"].pop("ratio_guard")
        if config.grpo.k3_cap is None:
            contract["grpo"].pop("k3_cap")
        if config.grpo.prefix_reuse.mode == "disabled":
            contract["grpo"].pop("prefix_reuse")
        if config.grpo.advantage_policy == "historical_topk_zero_sum_v1":
            contract["grpo"].pop("advantage_policy")
        elif config.grpo.advantage_policy == "same_action_top_half_v1":
            contract["grpo"].pop("score_scale_floor")
        # Preserve the legacy schedule byte-for-byte for the default model-forward path.
        if config.grpo.reference_cache.source != "model_forward":
            contract["grpo"]["reference_cache"] = config.grpo.reference_cache.model_dump()
    # Historical reference schedules predate this explicit selector. New
    # execution identity is frozen separately; retain read-only artifact hashes.
    if config.model.gdn_backend == "reference_pytorch":
        contract["model"].pop("gdn_backend", None)
    if config.algorithm is not None and not config.algorithm.group_ids:
        contract["algorithm"].pop("group_ids", None)
    return contract


def memory_contract(memory):
    """Keep default operational fields compatible with pre-existing checkpoints."""
    result = memory.model_dump()
    defaults = Memory()
    for name in ("auto_offload", "oom_retry", "memory_telemetry", "host_offload", "memory_pressure", "adam_moment_offload"):
        if getattr(memory, name) == getattr(defaults, name):
            result.pop(name, None)
    # Preserve historical schedule contracts until trace retry behavior is
    # explicitly selected independently from whole-update retries.
    if memory.trace_oom_retry is None:
        result.pop("trace_oom_retry", None)
    if memory.shared_trace_host_budget_gib is None:
        result.pop("shared_trace_host_budget_gib")
    if not memory.offload_host_reserve_gib:
        result.pop("offload_host_reserve_gib")
    if memory.host_offload.enabled or memory.activation_offload == "memory_pressure":
        from RL.allocator import HOST_POLICY_VERSION, HOST_NATIVE_CACHE_MB
        result["offload_policy_version"] = HOST_POLICY_VERSION
        result["host_allocator_backend"] = "torch_size_separated"
        result["host_native_cache_max_block_bytes"] = HOST_NATIVE_CACHE_MB * 2**20
    return result
