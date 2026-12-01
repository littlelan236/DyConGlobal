"""Immutable, small offline-baseline reward/supervision views of exact token shards."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path

from core.io import hash_json, read_json, write_json

VERSION = "baseline_loop_step_view_v1"


def marker_steps(trajectory):
    """Map persisted single-output and cross-step loop evidence to response ordinals."""
    from hidden.artifacts import response_records
    responses = list(response_records(trajectory))
    steps, kinds = set(), set()

    def visit(value, ordinal=None):
        if isinstance(value, dict):
            for key, marker in value.items():
                if key == "loop_detection" and isinstance(marker, dict) and marker:
                    start, end = marker.get("start_step"), marker.get("end_step")
                    if (type(start) is int and type(end) is int and 0 <= start <= end):
                        last = ordinal if ordinal is not None else len(responses) - 1
                        first = last - (end - start)
                        if first < 0 or last >= len(responses):
                            raise ValueError("Cross-step loop marker exceeds response coverage")
                        steps.update(range(first, last + 1))
                        kinds.add("reasoning_action")
                elif key in {"reasoning_loop", "dycon_reasoning_loop"} and isinstance(marker, dict) and marker:
                    if ordinal is not None:
                        steps.add(ordinal)
                        kinds.add("token_period")
                elif key not in {"response", "messages"}:
                    visit(marker, ordinal)
        elif isinstance(value, list):
            for item in value:
                visit(item, ordinal)

    # Inspect step evidence separately; do not mistake another step's nested
    # marker for the current response. Terminal/info markers map to the end.
    for ordinal, (_, message, response) in enumerate(responses):
        visit(message.get("extra") or {}, ordinal)
        visit(response, ordinal)
    for message in trajectory.get("messages", []):
        if not isinstance((message.get("extra") or {}).get("response"), dict):
            visit(message.get("extra") or {})
    visit(trajectory.get("info") or {})
    return sorted(steps), sorted(kinds)


def collect_loop_evidence(root, dataset, output):
    """Read only each selected raw trajectory once, without native-token audits."""
    from hidden.artifacts import response_records
    from rollout.agent import _step_fingerprint
    from rollout.step_loop import StepLoopDetector
    root, dataset = Path(root), Path(dataset)
    manifest = read_json(dataset / "manifest.json")
    records, counts = {}, Counter()
    for run_id in sorted({e["run"] for e in manifest["entries"]}):
        run = root / "runs" / run_id
        if not (run / "evidence.json").is_file():
            counts["missing_run"] += 1
            continue
        data = read_json(run / "evidence.json")
        cfg = read_json(run / "resolved-config.json")
        opts = cfg.get("agent") or {}
        for entry in (e for e in manifest["entries"] if e["run"] == run_id):
            row = data["rollouts"].get(entry["rollout"])
            if row is None:
                counts["missing_rollout"] += 1
                continue
            path = root / row["trajectory_path"]
            if not path.is_file():
                counts["missing_trajectory"] += 1
                continue
            trajectory = read_json(path)
            responses = list(response_records(trajectory))
            steps, kinds = marker_steps(trajectory)
            steps, kinds = set(steps), set(kinds)
            # Reuse the agent's normalized reasoning/action fingerprint and
            # periodic detector, including the same reset after format errors.
            detector = StepLoopDetector(opts.get("loop_repeat_limit", 8), opts.get("loop_max_period", 7))
            ordinals = []
            for ordinal, (_, message, _) in enumerate(responses):
                if not (message.get("extra") or {}).get("actions"):
                    detector.clear()
                    ordinals = []
                    continue
                ordinals.append(ordinal)
                hit = detector.feed(_step_fingerprint(message), match_policy="exact_reasoning_content_and_actions_v1")
                if hit:
                    size = hit["period"] * hit["repeats"]
                    steps.update(ordinals[-size:])
                    kinds.add("reasoning_action")
            if steps:
                records[entry["id"]] = {"agent_steps": sorted(steps), "kinds": sorted(kinds),
                    "trajectory_sha256": entry["trajectory_sha256"], "responses": len(responses)}
            counts["trajectories_read"] += 1
    report = {"version": VERSION, "source_manifest": hash_json(manifest),
              "entries": records, "counts": dict(counts)}
    if Path(output).exists():
        raise FileExistsError(output)
    write_json(output, report)
    return {"output": str(output), "loop_trajectories": len(records), **dict(counts)}


def _view_entry(arguments):
    dataset, entry, settings, evidence = arguments
    from runtime.serving.reasoning_loop import ReasoningLoopDetector
    from RL.offline_baseline import _read_shard
    rows = _read_shard(dataset, entry)
    if not rows:
        return None, "empty_trajectory"
    loop_steps, kinds = set(evidence.get("agent_steps", [])), set(evidence.get("kinds", []))
    if evidence and evidence["trajectory_sha256"] != entry["trajectory_sha256"]:
        raise ValueError("Loop evidence belongs to another trajectory")
    if evidence and evidence["responses"] != len(rows):
        raise ValueError("Loop evidence response coverage differs from exact tokens")
    # Token evidence is inspected once, including post-think-close output.
    # No tokenizer, retokenization, native re-import, or content SHA is needed.
    for row in rows:
        if ReasoningLoopDetector(settings["token_loop"], []).feed(row["completion_token_ids"]):
            loop_steps.add(row["agent_step"])
            kinds.add("token_period")
    available = {r["agent_step"] for r in rows}
    if not loop_steps.issubset(available):
        raise ValueError("Loop evidence agent step is outside the trajectory")
    if entry.get("failure") == "reasoning_loop" and not loop_steps:
        return None, "loop_step_unlocated"
    loop_only = settings.get("loop_supervision", "loop_steps") == "loop_steps"
    selected = [r for r in rows if not loop_only or not loop_steps or r["agent_step"] in loop_steps]
    tokens = sum(len(r["completion_token_ids"]) for r in selected)
    if not tokens:
        return None, "empty_supervision"
    lengths, previous = [], 0
    for row in rows:
        previous = row.get("prefix_tokens", 0) + len(row["input_token_ids"])
        lengths.append(previous)
    updated = {**entry, "bytes": (Path(dataset) / "trajectories" / (entry["id"] + ".json")).stat().st_size,
               "supervised_tokens": tokens,
               "input_tokens_max": max(lengths)}
    if loop_steps:
        reward, failure = settings["loop_reward"], "reasoning_loop"
    elif entry.get("failure") == "LimitsExceeded":
        reward, failure = settings["limits_exceeded_reward"], "LimitsExceeded"
    else:
        reward, failure = rows[0]["advantage"], entry.get("failure")
    updated.update(raw_reward=reward, failure=failure,
        training_view={"version": VERSION, "supervised_agent_steps": sorted(loop_steps) if loop_steps and loop_only else None,
                       "loop_agent_steps": sorted(loop_steps),
                       "loop_kinds": sorted(kinds)})
    return updated, None


def _full_completion_entry(entry):
    """Reuse sealed loop labels/rewards without reading or detecting tokens again."""
    view = dict(entry["training_view"])
    view.setdefault("loop_agent_steps", view.get("supervised_agent_steps") or [])
    view["supervised_agent_steps"] = None
    return {**entry, "supervised_tokens": entry["tokens"], "training_view": view}, None


def prepare_view(root, config_path):
    """Create a versioned view with hard links; source token shards stay untouched."""
    import yaml
    from core.config import ParallelReasoningLoop
    from RL.offline_baseline import prepare_task_reward_stats
    settings = yaml.safe_load(Path(config_path).read_text())
    allowed = {"source_dataset", "output", "loop_evidence", "loop_reward", "limits_exceeded_reward",
               "workers", "token_loop", "loop_supervision"}
    if set(settings) - allowed:
        raise ValueError("Unknown baseline view settings: " + str(sorted(set(settings) - allowed)))
    root = Path(root)
    source, output = (root / settings["source_dataset"]).resolve(), (root / settings["output"]).resolve()
    if output.exists():
        raise FileExistsError(output)
    manifest = read_json(source / "manifest.json")
    sealed_view = any(e.get("training_view") for e in manifest["entries"])
    if sealed_view:
        if settings.get("loop_supervision") != "full_completion":
            raise ValueError("Derive loop views from the original token dataset")
        settings = {**manifest["view_config"], **settings}
    scope = settings.setdefault("loop_supervision", "loop_steps")
    if scope not in {"loop_steps", "full_completion"}:
        raise ValueError("loop_supervision must be loop_steps or full_completion")
    for key in ("loop_reward", "limits_exceeded_reward"):
        value = settings.setdefault(key, -3.)
        if type(value) not in {int, float} or not math.isfinite(value) or value >= 0:
            raise ValueError(key + " must be finite and negative")
    loop_options = {"enabled": True, "include_post_close": True, **settings.get("token_loop", {})}
    settings["token_loop"] = ParallelReasoningLoop(**loop_options).model_dump()
    if not settings["token_loop"]["enabled"] or not settings["token_loop"]["include_post_close"]:
        raise ValueError("Baseline loop view requires complete-output token detection")
    if sealed_view:
        for key in ("loop_reward", "limits_exceeded_reward", "token_loop"):
            if settings[key] != manifest["view_config"][key]:
                raise ValueError("Full-completion conversion must preserve sealed " + key)
    evidence = (read_json(root / settings["loop_evidence"])
                if not sealed_view and settings.get("loop_evidence") else {"entries": {}})
    if evidence.get("source_manifest", hash_json(manifest)) != hash_json(manifest):
        raise ValueError("Loop evidence belongs to another dataset snapshot")
    workers = settings.get("workers", 2)
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("Baseline view workers must be 1..8")
    output.mkdir(parents=True)
    (output / "trajectories").mkdir()
    # This command is an explicit dataset transformation, not a startup check.
    # It parses each original shard once; each result is just compact metadata.
    arguments = ((source, entry, settings, evidence["entries"].get(entry["id"], {}))
                 for entry in manifest["entries"])
    executor = ProcessPoolExecutor(workers) if not sealed_view and workers > 1 else None
    results = (map(_full_completion_entry, manifest["entries"]) if sealed_view else
               executor.map(_view_entry, arguments, chunksize=1) if executor else map(_view_entry, arguments))
    entries, discarded, counts = [], [], Counter()
    try:
        for original, (entry, reason) in zip(manifest["entries"], results):
            if reason:
                discarded.append({"id": original["id"], "reason": reason})
            else:
                # Hard links are safe within the immutable dataset convention,
                # avoid copying multi-GB token arrays and pass owned_path rules.
                os.link(source / "trajectories" / (entry["id"] + ".json"),
                        output / "trajectories" / (entry["id"] + ".json"))
                entries.append(entry)
                counts[entry["failure"] or "normal"] += 1
        result = {**manifest, "entries": entries, "view_version": VERSION,
                  "source_dataset": str(source), "view_config": settings, "discarded": discarded}
        write_json(output / "manifest.json", result)
        stats = prepare_task_reward_stats(output)
    finally:
        if executor:
            executor.shutdown(wait=True, cancel_futures=True)
    return {"output": str(output), "trajectories": len(entries), "tasks": len(stats["tasks"]),
            "active_tasks": sum(t["std"] > 0 for t in stats["tasks"].values()),
            "counts": dict(counts), "discarded": discarded,
            "supervised_tokens": sum(e["supervised_tokens"] for e in entries)}
