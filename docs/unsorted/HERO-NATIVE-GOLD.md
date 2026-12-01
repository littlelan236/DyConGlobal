# HERO native SWE gold evaluation

HERO imports use the `hero640/minisweagent` binding with the existing `native_swe`
adapter and container/image lease lifecycle. Official SWE-bench bindings remain
versioned independently. This initial qualification supports task-based gold
replay for SWE-Gym and Multi-SWE. SWE-rebench is deliberately excluded pending a
real test command. Model rollout and post-hoc model-patch scoring are not yet
qualified for this backend.

Use the project runner environment and formal CLI:

```bash
dycon hero runtime-prepare --gym-archive GYM.tar.gz --multi-archive MULTI.tar.gz --dependencies PARSER_DEPENDENCIES
dycon hero import --source PUBLISHED_DATASET --revision REVISION --runtime-root runtime/harnesses/hero-evaluation-v1
# Edit root config.yaml as described below, then freeze the run.
dycon run create RUN --operation harness --partition train
dycon harness prepare RUN --gold
dycon run start RUN --detach
dycon harness status RUN
dycon run cancel RUN --reason 'Stop gold evaluation'
```

Root config selects `benchmark.backend: hero640`, `benchmark.snapshot_ref` from
the import receipt, and `agent.backend: minisweagent`. Container working directory
and conda activation follow each task's published metadata. Published images use
the caller's configured Docker daemon. They stream through existing load slots,
disk reservations, leases and cleanup without intermediate image archives.
Image loading accepts Docker's successful exit directly; it performs no
post-load identity/existence check. The ready manifest digest is used for
container creation, rather than substituting its config digest.
For a stopped historical run affected by the removed post-load check,
`dycon hero images-recover RUN` enrolls only images identified by that execution's
actual Docker load receipts and cleans them through the existing image lease
manager. Container cleanup must already be complete. It never prunes the daemon.
External store roots are explicitly registered in the frozen execution context;
manifest and blob containment rules still apply. Provider-verified images use
descriptor byte counts without reading all layers for hashes. Imported evaluation
metadata and runtime identity use byte counts and modification times.

SWE-Gym upstream revision: `16dd480cce9b27bf111a362d280881c6def5d2a7`.
Multi-SWE upstream revision: `24f493f8a103e72312ded4f6b9c89f081d69cb09`.
The upstream sources are isolated from the runner's installed `swebench==4.1.0`.
Only parser modules are imported in subprocesses; eager upstream collection/build
entrypoints are skipped by package namespace registration. The SWE-Gym repo-case
compatibility patch is recorded by the runtime publication. Multi-SWE uses its
upstream per-repository parser, rather than a generic pass/fail regex.

Agent catalog entries contain the published prompt and references to scoring
metadata, without embedding gold/test patches in the prompt. Scoring metadata is
imported once, made read-only, and frozen into the run selection by reference.
Imports select only ready SWE-Gym and Multi-SWE images, reporting missing counts.

Gold applies the solution patch to a fresh image container. SWE-Gym generates its
upstream evaluation script without unnecessary environment-build metadata calls;
extended tasks use their supplied scripts. Instrumentation checks test-patch
application and preserves the actual test command exit code before upstream test
cleanup. Multi-SWE's `/home/test-run.sh` applies its own test patch once; the exact
runner is saved and scripts that may reset/checkout the submitted patch require
review rather than silently discarding it.

With the default `benchmark.hero_review_enabled: true`, expected tests must be observed in parser output. Missing/unparseable tests,
timeouts, killed commands, patch failures and infrastructure errors keep
`resolved: null` (`Review`). An observed expected failure is unresolved. A zero
exit code alone never establishes resolution. Each source route also receives a
fresh no-fix negative control. `controls.json` reports whether each control is
negative before the fix and positive with gold; this is distinct from individual
gold outcomes and does not assert benchmark-wide qualification.

Set `benchmark.hero_review_enabled: false` in root config before creating a new
run to disable additional evidence review. This setting is frozen in the run,
gold request, evaluation identity and reports. In this mode the raw upstream
evaluation scripts run without the added script guards. SWE-Gym uses its pinned
`get_eval_report`; Multi-SWE uses HERO's unchanged `prebuilt_report_from_log`
functions from revision `9558bbe458e30fdb879ec92ba7ada04d1c75f212` (vendored in
`benchmark_evaluation/hero_upstream.py`). Verdicts are accepted directly without
the extra expected-test completeness checks. Actual exceptions, timeouts, killed
executions and cleanup errors are `error` with `resolved: null`; they are never
converted to unresolved or success. A normal nonzero test exit is passed to the
upstream scorer. This mode produces no `Review` statuses.

Execution uses the existing supervisor, cancellation, process identity and cleanup
receipts. `harness/gold-plan.json` freezes the evaluation request. Progress is
written atomically to `harness/status.json`; per-task single test logs and parsed
statuses live in `harness/evaluations/gold/subjects/`. Resume skips settled task
reports; a fresh run is required to retest reviewed failures after fixes. This
path creates no synthetic rollout trajectories and starts no model/GPU service.

For the 2026-11-26 published snapshot, the cohort is 224 SWE-Gym plus 138
Multi-SWE tasks (362 total); 128 plus 100 images are unavailable. Suggested gold
configuration is four harness workers and 1800 seconds per evaluation, with image
cleanup enabled. Full evaluation is a detached, multi-hour workload; the launcher
receipt is not evidence of completed gold evaluation.
