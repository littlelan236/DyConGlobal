"""Harness selection and execution services bound to a run."""

from __future__ import annotations

from pathlib import Path

from application.execution.evidence import RunEvidence
from core.config import load_snapshot
from core.io import hash_json, identifier, read_json, write_json

from .run_plan import load_plan


def prepare(root, run_id, rollout_ids=(), source_run=None, incremental=False, gold=False):
    loaded = load_plan(root, run_id)
    if gold:
        if rollout_ids or source_run or incremental:
            raise ValueError('Task gold preparation cannot select rollout subjects')
        from benchmark_evaluation.hero import prepare as prepare_gold
        return prepare_gold(loaded)
    if loaded['config'].get('benchmark', {}).get('backend') == 'webarena_verified':
        from application.execution.webarena_harness import prepare as prepare_webarena
        return prepare_webarena(root, run_id, rollout_ids, source_run, incremental)
    if loaded['config'].get('benchmark',{}).get('backend')=='skillsbench':
        raise ValueError('SkillsBench uses the live official verifier before sandbox cleanup; exported files are not a complete state snapshot for post-hoc re-evaluation')
    if loaded['config'].get('benchmark', {}).get('backend') in {'swebench_pro_v2', 'terminalbench_2_1'}:
        from application.execution.harbor_harness import prepare as prepare_harbor
        return prepare_harbor(root, run_id, rollout_ids, source_run, incremental)
    root = Path(root).resolve()
    source_run = source_run or run_id
    target = loaded["run"] / "harness/selection.json"
    if target.exists() and not incremental:
        from core.io import owned_path, sha256
        frozen = read_json(target)
        proof = read_json(target.with_name("selection-receipt.json"))
        if hash_json(frozen) != proof["selection_sha256"]:
            raise ValueError("Harness selection was modified")
        if frozen.get("source_run_id", run_id) != source_run or (
                rollout_ids and sorted(rollout_ids) != sorted(frozen["rollout_ids"])):
            raise ValueError("Harness selection is already frozen; create a new run")
        for rid, row in frozen["rollouts"].items():
            for kind in ("trajectory", "patch"):
                if sha256(owned_path(root, row[kind+"_path"])) != row[kind+"_sha256"]:
                    raise ValueError(f"Changed {kind}: {rid}")
        return {"run_id": run_id, "rollout_count": len(frozen["rollout_ids"]), "selection": str(target)}
    run_catalog = RunEvidence(root, source_run)
    run_data = run_catalog.read()
    if source_run != run_id:
        import copy
        run_data = copy.deepcopy(run_data)
        for key, destination in loaded["config"]["selection"]["tasks"].items():
            if key not in run_data["tasks"]:
                continue
            source = run_data["tasks"][key]
            def benchmark_payload(row):
                value = copy.deepcopy(row)
                instance = value.get("instance", {})
                instance.pop("environment_overrides", None)
                instance.pop("nas_image", None)
                return value
            # Partition/catalog administration may differ, but the full source
            # instance (patches, base, required IDs) must remain byte-equivalent.
            if benchmark_payload(source).get("instance") != benchmark_payload(destination).get("instance"):
                raise ValueError("Source/destination benchmark payload changed: " + key)
            run_data["tasks"][key] = destination
    if incremental:
        frozen = read_json(target) if target.exists() else {"rollout_ids": [], "rollouts": {}}
        previously_graded = set()
        evaluations_dir = loaded["run"] / "harness" / "evaluations"
        if evaluations_dir.exists():
            for summary_path in evaluations_dir.glob("*/summary.json"):
                try:
                    summary = read_json(summary_path)
                    previously_graded.update(rid for rid, outcome in summary.get("outcomes", {}).items()
                                             if outcome.get("status") == "completed")
                except (OSError, ValueError, TypeError):
                    continue
        existing = set(frozen.get("rollout_ids", [])) - previously_graded
        candidates = {rid: row for rid, row in run_data["rollouts"].items()
                     if row.get("submission_status") == "submitted"
                     and row.get("evaluation_status") not in {"completed", "running"}
                     and rid not in previously_graded
                     and not row.get("provenance", {}).get("quarantined")}
        if rollout_ids:
            explicit = set(rollout_ids)
            unknown = explicit - set(run_data["rollouts"])
            if unknown:
                raise ValueError(f"Unknown rollout IDs: {sorted(unknown)}")
            # Explicit incremental requests add only never-evaluated subjects.
            # Do not carry Review or any existing frozen selection into the batch.
            requested = sorted(rid for rid in explicit & set(candidates)
                               if run_data["rollouts"][rid].get("evaluation_status", "not_run") == "not_run")
        else:
            requested = sorted(existing | set(candidates))
        selected = {rid: run_data["rollouts"].get(rid, frozen["rollouts"].get(rid)) for rid in requested}
        selected = {rid: row for rid, row in selected.items() if row is not None}
        if not selected:
            raise ValueError("Incremental harness selection has no submitted unevaluated trajectories")
        task_keys = {row["task_key"] for row in selected.values()}
        selection = {"schema_version": 1, "run_id": run_id, "source_run_id": source_run,
                     "evidence_sha256": hash_json(run_data), "rollout_ids": sorted(selected),
                     "tasks": {key: run_data["tasks"][key] for key in task_keys},
                     "rollouts": selected}
        write_json(target, selection)
        write_json(target.with_name("selection-receipt.json"), {"selection_sha256": hash_json(selection), "incremental": True})
        return {"run_id": run_id, "rollout_count": len(selected), "new_rollout_count": len(set(candidates)-existing), "selection": str(target), "incremental": True}
    from rollout.retry import enabled
    source_snapshot = root / 'runs' / source_run / 'resolved-config.json'
    final_only = source_snapshot.exists() and enabled(load_snapshot(root, source_run))
    task_keys = {row["task_key"] for row in loaded["tasks"]["tasks"]}
    if rollout_ids:
        requested = list(rollout_ids)
        if len(requested) != len(set(requested)):
            raise ValueError("Duplicate rollout IDs")
    else:
        requested = run_catalog.select()["rollout_ids"] if final_only else [
            rid for rid, row in run_data["rollouts"].items()
            if not row.get("provenance", {}).get("quarantined")]
    missing = set(requested) - set(run_data["rollouts"])
    if missing:
        raise ValueError(f"Unknown rollout IDs: {sorted(missing)}")
    selected = (run_catalog.select(requested)["rollouts"] if requested else {}) if final_only else {
        rid: run_data["rollouts"][rid] for rid in requested}
    if any(row["task_key"] not in task_keys or row["provenance"].get("quarantined") for row in selected.values()):
        raise ValueError("Harness selection crosses run tasks or includes quarantined trajectories")
    selection = {
        "schema_version": 1,
        "run_id": run_id,
        "source_run_id": source_run,
        "evidence_sha256": hash_json(run_data),
        "rollout_ids": requested,
        "tasks": {key: run_data["tasks"][key] for key in {r["task_key"] for r in selected.values()}},
        "rollouts": selected,
    }
    if not requested:
        raise ValueError("Harness selection is empty")
    target = loaded["run"] / "harness" / "selection.json"
    from core.io import owned_path, sha256
    for rid, row in selected.items():
        for kind in ("trajectory", "patch"):
            if sha256(owned_path(root, row[kind+"_path"])) != row[kind+"_sha256"]:
                raise ValueError(f"Changed {kind}: {rid}")
    if target.exists() and read_json(target) != selection:
        raise ValueError("Harness selection is already frozen; create a new run")
    write_json(target, selection)
    write_json(target.with_name("selection-receipt.json"), {"selection_sha256": hash_json(selection)})
    return {"run_id": run_id, "rollout_count": len(requested), "selection": str(target)}


def run(root, run_id, eval_id, gold=False, incremental=False):
    loaded = load_plan(root, run_id)
    if loaded['config'].get('benchmark', {}).get('backend') == 'hero640':
        from benchmark_evaluation.hero import evaluate
        return evaluate(loaded['config'], loaded['run'], identifier(eval_id), gold, incremental)
    if loaded['config'].get('benchmark', {}).get('backend') == 'webarena_verified':
        from application.execution.webarena_harness import run as run_webarena
        return run_webarena(root, run_id, eval_id, gold, incremental)
    if loaded['config'].get('benchmark',{}).get('backend')=='skillsbench':
        raise ValueError('SkillsBench post-hoc re-evaluation requires a qualified complete state snapshot; run the live verifier within the original attempt')
    if loaded['config'].get('benchmark', {}).get('backend') in {'swebench_pro_v2', 'terminalbench_2_1'}:
        from application.execution.harbor_harness import run as run_harbor
        return run_harbor(root, run_id, eval_id, gold, incremental)
    selection = read_json(loaded["run"] / "harness" / "selection.json")
    receipt = read_json(loaded["run"] / "harness/selection-receipt.json")
    if hash_json(selection) != receipt["selection_sha256"]:
        raise ValueError("Harness selection changed after prepare")
    cfg = load_snapshot(root, run_id)
    from core.config import resolve
    current_config = resolve(Path(root) / "config.yaml")
    current_wheelhouse = current_config["environment"].get("wheelhouse")
    same_backend = (current_config.get("benchmark", {}).get("backend", "swebench")
                    == cfg.get("benchmark", {}).get("backend", "swebench"))
    if (current_wheelhouse and same_backend and not loaded["plan"].get("online_contract")
            and not cfg["environment"].get("variables", {}).get("DYCON_SWEBENCH_FROZEN_ENVIRONMENT")):
        from runtime.wheelhouse import verify
        verify(current_wheelhouse, deep=False)
        cfg["environment"] = {**cfg.get("environment", {}), "wheelhouse": current_wheelhouse}
    if not loaded["plan"].get("online_contract"):
        cfg.get("execution", {}).pop("online_rl_failure_policy", None)
    cfg["selection"] = selection
    from benchmark_evaluation.harness import evaluate

    return evaluate(cfg, loaded["run"], identifier(eval_id), gold, incremental=incremental)
