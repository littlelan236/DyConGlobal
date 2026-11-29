"""Run-scoped rollout and evaluation evidence index."""
from __future__ import annotations

import copy
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

from application.execution.subject import artifact_kinds, subject_digest, verify_subject
from core.io import artifact_reference, hash_json, identifier, now, owned_path, read_json, sha256, write_json
from core.locking import file_lock


def record_evidence_timing(root, run_id, event, **fields):
    """Append bounded structured timings without contending on evidence.lock."""
    path = Path(root).resolve() / "state" / "evidence-timings.jsonl"
    record = {"timestamp": now(), "run_id": run_id, "event": event, **fields}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)
    except OSError:
        # Diagnostics must never change evidence registration behavior.
        pass


class RunEvidence:
    filename = "evidence.json"

    def __init__(self, root, run_id):
        self.root = Path(root).resolve()
        self.run_id = identifier(run_id)
        self.path = self.root / "runs" / self.run_id / self.filename

    def empty(self):
        return {"schema_version": 1, "rollouts": {}, "evaluations": {}, "tasks": {}, "run_id": self.run_id, "revision": 0}

    def read(self, *, validate=True):
        if not self.path.exists():
            return self.empty()
        data = read_json(self.path)
        if data.get("schema_version") not in (1, 2):
            raise ValueError(f"Unsupported run catalog schema: {self.path}")
        if validate:
            self.validate(data)
        return data

    @contextmanager
    def transaction(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        timing = {"pid": os.getpid(), "outcome": "error"}
        wait_started = time.perf_counter()
        lock_started = None
        try:
            with file_lock(self.path.with_suffix(".lock")):
                lock_started = time.perf_counter()
                timing["lock_wait_seconds"] = lock_started - wait_started
                phase = time.perf_counter()
                original = self.read()
                timing["read_validate_seconds"] = time.perf_counter() - phase
                phase = time.perf_counter()
                data = copy.deepcopy(original)
                timing["copy_seconds"] = time.perf_counter() - phase
                timing["rollout_count_before"] = len(original.get("rollouts", {}))
                timing["task_count_before"] = len(original.get("tasks", {}))
                yield data
                phase = time.perf_counter()
                self.validate(data)
                timing["write_validate_seconds"] = time.perf_counter() - phase
                changed = data != original
                timing["changed"] = changed
                if changed:
                    data["revision"] = original["revision"] + 1
                    phase = time.perf_counter()
                    write_json(self.path, data)
                    timing["serialize_fsync_replace_seconds"] = time.perf_counter() - phase
                timing["rollout_count_after"] = len(data.get("rollouts", {}))
                timing["task_count_after"] = len(data.get("tasks", {}))
                timing["outcome"] = "committed" if changed else "unchanged"
        finally:
            if lock_started is not None:
                timing["lock_held_seconds"] = time.perf_counter() - lock_started
            timing["total_seconds"] = time.perf_counter() - wait_started
            record_evidence_timing(self.root, self.run_id, "catalog_transaction", **timing)

    def register_rollout(self, rollout_id, row, task):
        identifier(rollout_id)
        with self.transaction() as data:
            if rollout_id in data["rollouts"]:
                existing = data["rollouts"][rollout_id]
                if existing != row:
                    raise ValueError(f"Conflicting rollout evidence: {rollout_id}")
                return
            key = row["task_key"]
            if key in data["tasks"] and data["tasks"][key] != task:
                raise ValueError("Conflicting run task definition")
            data["tasks"][key] = task
            if row.get("evaluation_subject", {}).get("kind") in {"workspace", "web_trace", "live_state"}:
                data["schema_version"] = 2
            data["rollouts"][rollout_id] = row

    def record_evaluation(self, eval_id, report_path, outcomes, provenance):
        identifier(eval_id)
        report = owned_path(self.root, report_path)
        if not report.is_relative_to(self.path.parent.resolve()):
            raise ValueError("Evaluation report must live in its owning run")
        with self.transaction() as data:
            if eval_id in data["evaluations"]:
                raise FileExistsError(eval_id)
            for rid, result in outcomes.items():
                row = data["rollouts"][rid]
                digest_key, digest = subject_digest(row)
                if result.get(digest_key) != digest:
                    raise ValueError("Evaluation subject mismatch")
                row.update(evaluation_status=result["status"], resolved=result["resolved"],
                           selected_evaluation_id=eval_id)
                from benchmark_evaluation.swebench_settlement import validate as validate_scoring
                validate_scoring(result)
                for field in ("scoring_policy", "scoring_eligible", "reward", "effective_resolved", "verifier_audit"):
                    row.pop(field, None)
                    if field in result:
                        row[field] = copy.deepcopy(result[field])
            data["evaluations"][eval_id] = {
                "report_path": artifact_reference(self.root, report),
                "report_sha256": sha256(report), "outcomes": outcomes, "provenance": provenance,
            }

    def validate(self, data):
        from catalog.store import Task
        if data.get("run_id") != self.run_id:
            raise ValueError("Run evidence belongs to another run")
        if type(data.get("revision")) is not int or data["revision"] < 0:
            raise ValueError("Invalid run evidence revision")
        for key, task in data["tasks"].items():
            Task.model_validate(task)
            if key != hash_json({k: task[k] for k in ("benchmark", "revision", "instance_id")}):
                raise ValueError("Run task key does not match benchmark identity")
        for rid, row in data["rollouts"].items():
            identifier(rid)
            if row["task_key"] not in data["tasks"] or row["run_id"] != self.run_id:
                raise ValueError("Run rollout/task binding changed")
            status, resolved = row["evaluation_status"], row["resolved"]
            if status not in ("not_run", "running", "completed", "completed_unknown", "infra_error", "ConnectionError", "VerifierError", "Review"):
                raise ValueError("Invalid evaluation status")
            if status == "completed" and type(resolved) is not bool:
                raise ValueError("Completed evaluation requires a boolean resolved outcome")
            if status != "completed" and resolved is not None:
                raise ValueError("Only completed supported evaluations have a success outcome")
            if resolved and row["submission_status"] != "submitted" and "subject" not in artifact_kinds(row):
                raise ValueError("Unsubmitted trajectory cannot be resolved")
            eid = row["selected_evaluation_id"]
            if status == "completed" and not eid:
                raise ValueError("Completed outcome needs evaluation evidence")
            if eid:
                outcome = data["evaluations"][eid]["outcomes"][rid]
                if outcome.get(subject_digest(row)[0]) != subject_digest(row)[1]:
                    raise ValueError("Evaluation must bind the exact rollout subject")
                if outcome["status"] != status or outcome["resolved"] != resolved:
                    raise ValueError("Rollout outcome disagrees with selected evaluation")
                if outcome.get("scoring_policy"):
                    for field in ("scoring_policy", "scoring_eligible", "reward", "effective_resolved", "verifier_audit"):
                        if row.get(field) != outcome.get(field):
                            raise ValueError("Rollout scoring projection disagrees with selected evaluation")
        for evaluation in data["evaluations"].values():
            for rid, outcome in evaluation["outcomes"].items():
                from benchmark_evaluation.swebench_settlement import validate as validate_scoring
                validate_scoring(outcome)
                if rid not in data["rollouts"] or outcome.get(subject_digest(data["rollouts"][rid])[0]) != subject_digest(data["rollouts"][rid])[1]:
                    raise ValueError("Evaluation outcome binds an unknown rollout or different subject")

    def select(self, rollout_ids=(), *, partition=None, audit=True):
        data = self.read(validate=audit)
        requested = list(rollout_ids)
        if len(requested) != len(set(requested)):
            raise ValueError("Duplicate rollout IDs")
        missing = set(requested) - set(data["rollouts"])
        if missing:
            raise ValueError(f"Unknown rollout IDs in run {self.run_id}: {sorted(missing)}")
        if requested:
            ids = requested
        else:
            from rollout.retry import default_final_ids
            final_ids = default_final_ids(self.root, self.run_id, data)
            ids = sorted(data["rollouts"]) if final_ids is None else final_ids
        rows = {}
        for rid in ids:
            row = data["rollouts"][rid]
            task = data["tasks"][row["task_key"]]
            eligible = not row.get("provenance", {}).get("quarantined")
            eligible &= (task["partition"] != "excluded" if partition is None else task["partition"] == partition)
            if not eligible:
                if requested:
                    raise ValueError(f"Excluded/quarantined rollout or partition mismatch: {rid}")
                continue
            rows[rid] = copy.deepcopy(row)
            if requested and row.get("sample_key"):
                result_path = self.path.parent / "rollout/tasks" / task["instance_id"] / "repetitions" / row["repetition_id"] / "result.json"
                final = read_json(result_path) if result_path.exists() else {}
                rows[rid]["selection_role"] = "accepted_final" if final.get("rollout_id") == rid and final.get("disposition", "accepted") == "accepted" else "explicit_intermediate"
        return {"source_run_id": self.run_id, "evidence_revision": data["revision"],
                "evidence_sha256": hash_json(data), "rollout_ids": sorted(rows), "rollouts": rows,
                "tasks": {r["task_key"]: copy.deepcopy(data["tasks"][r["task_key"]]) for r in rows.values()}}

    def verify(self):
        data = self.read()
        for rid, row in data["rollouts"].items():
            for field in artifact_kinds(row):
                if sha256(owned_path(self.root, row[field + "_path"])) != row[field + "_sha256"]:
                    raise ValueError(f"Changed {field}: {rid}")
            verify_subject(self.root, row)
        for evaluation in data["evaluations"].values():
            if sha256(owned_path(self.root, evaluation["report_path"])) != evaluation["report_sha256"]:
                raise ValueError("Changed evaluation report")
        from rollout.retry import verify_counts
        stage_path = self.path.parent / "status.json"
        counts = verify_counts(self.path.parent) if stage_path.exists() and read_json(stage_path).get("stage") in {"complete", "failed", "cancelled"} else {"checked_at_finish": False}
        return {"run_id": self.run_id, "rollouts": len(data["rollouts"]),
                "evaluations": len(data["evaluations"]), "verified": True, "rollout_counts": counts}



def verified_trajectory(root, evidence, run_evidence=None):
    """Resolve capture identity inside its explicit producer run."""
    root = Path(root).resolve()
    rid = evidence["rollout_id"]
    path = Path(evidence.get("trajectory_path", ""))
    if rid.startswith("startup-"):
        path = path if path.is_absolute() else owned_path(root, str(path))
        if not path.resolve().is_relative_to(root / "runs") or sha256(path) != evidence["trajectory_sha256"]:
            raise ValueError("Startup diagnostic trajectory changed")
        return path
    if run_evidence is None:
        run_id = evidence.get("producer_run_id") or evidence.get("run_id")
        if not run_id:
            absolute = path if path.is_absolute() else root / path
            try:
                run_id = absolute.resolve().relative_to(root / "runs").parts[0]
            except (ValueError, IndexError):
                raise ValueError("Capture requires an explicit run identity") from None
        run_evidence = RunEvidence(root, run_id).read()
    elif isinstance(run_evidence, RunEvidence):
        run_evidence = run_evidence.read()
    row = run_evidence["rollouts"][rid]
    if row["trajectory_sha256"] != evidence["trajectory_sha256"]:
        raise ValueError("Capture and canonical trajectory hashes disagree")
    path = owned_path(root, row["trajectory_path"])
    if sha256(path) != row["trajectory_sha256"]:
        raise ValueError("Canonical trajectory bytes changed")
    return path
