"""Import published HERO tasks and freeze their native SWE evaluation identity."""
from __future__ import annotations

import ast
from collections import Counter
import json
from pathlib import Path
import tarfile

from catalog.store import Catalog
from core.io import hash_json, identifier, read_json, write_json

GYM_REVISION = "16dd480cce9b27bf111a362d280881c6def5d2a7"
MULTI_REVISION = "24f493f8a103e72312ded4f6b9c89f081d69cb09"
RUNTIME = "hero-evaluation-v1"


def file_reference(path):
    path = Path(path).resolve()
    info = path.stat()
    return {"path": str(path), "bytes": info.st_size, "mtime_ns": info.st_mtime_ns}


def check_reference(ref):
    path = Path(ref["path"])
    info = path.stat()
    if info.st_size != ref["bytes"] or info.st_mtime_ns != ref["mtime_ns"]:
        raise ValueError("Frozen HERO metadata changed: " + str(path))
    return path


def prepare_runtime(cfg, gym_archive, multi_archive, dependencies):
    """Publish upstream sources; no installation into the runner interpreter."""
    root = Path(cfg["project_root"]) / "runtime/harnesses" / RUNTIME
    if root.exists():
        raise FileExistsError("Use the existing runtime publication or a new version: " + str(root))
    root.mkdir(parents=True)
    import shutil
    try:
        for name, archive, revision in (("gym", gym_archive, GYM_REVISION),
                                         ("multi", multi_archive, MULTI_REVISION)):
            with tarfile.open(archive) as tar:
                top = tar.getmembers()[0].name.split('/')[0]
                if not top.endswith(revision[:7]):
                    raise ValueError("Upstream archive revision differs: " + top)
                target = root / name
                target.mkdir()
                tar.extractall(target, filter="data")
                checkout = target / top
                for child in list(checkout.iterdir()):
                    child.rename(target / child.name)
                checkout.rmdir()
        grading = root / "gym/swegym/harness/grading.py"
        text = grading.read_text()
        needle = '    log_parser = MAP_REPO_TO_PARSER[repo]'
        if text.count(needle) != 1:
            raise ValueError("SWE-Gym grading compatibility patch context changed")
        grading.write_text(text.replace(needle, '    repo = repo.lower()\n' + needle))
        shutil.copytree(dependencies, root / "python")
        parsers = {}
        ambiguous = set()
        for path in sorted((root / "multi/multi_swe_bench/harness/repos").rglob('*.py')):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', SyntaxWarning)
                tree = ast.parse(path.read_text())
            for node in tree.body:
                if not isinstance(node, ast.ClassDef):
                    continue
                for deco in node.decorator_list:
                    if (isinstance(deco, ast.Call) and isinstance(deco.func, ast.Attribute)
                            and deco.func.attr == 'register' and len(deco.args) == 2
                            and all(isinstance(x, ast.Constant) and isinstance(x.value, str)
                                    for x in deco.args)):
                        repo = '/'.join(x.value for x in deco.args).lower()
                        module = '.'.join(path.relative_to(root / 'multi').with_suffix('').parts)
                        if repo in parsers:
                            ambiguous.add(repo)
                        else:
                            parsers[repo] = {"module": module, "class": node.name}
        for repo in ambiguous:
            parsers.pop(repo)
        used = [root / 'gym/swegym/harness' / name for name in
                ['constants.py', 'test_spec.py', 'grading.py', 'log_parsers.py', 'utils.py']]
        receipt = {"schema_version": 1, "policy": RUNTIME, "gym_revision": GYM_REVISION,
                   "multi_revision": MULTI_REVISION, "repo_case_patch": True,
                   "root": str(root), "parsers": parsers, "ambiguous_repos": sorted(ambiguous),
                   "files": [file_reference(x) for x in used]}
        write_json(root / 'publication.json', receipt)
    except BaseException:
        # Keep failed preparation inspectable; never present it as published.
        raise
    return {"runtime": str(root), "multi_parser_count": len(parsers), "policy": RUNTIME}


def import_tasks(cfg, source, revision, runtime_root):
    revision = identifier(revision)
    source = Path(source).resolve()
    root = Path(cfg['project_root'])
    target = root / 'catalog/hero' / revision
    runtime = read_json(Path(runtime_root) / 'publication.json')
    if runtime['policy'] != RUNTIME:
        raise ValueError('Unsupported HERO runtime publication')
    ready = {x['instance_id']: x for x in _rows(source / 'images640.jsonl')}
    agents = {x['instance_id']: x for x in _rows(source / 'tasks640.agent.jsonl')}
    evaluators = {x['instance_id']: x for x in _rows(source / 'tasks640.evaluator.jsonl')}
    if target.exists():
        raise FileExistsError('Import revision already exists; choose a fresh revision')
    target.mkdir(parents=True)
    rows, counts, missing = [], Counter(), Counter()
    try:
        for iid, agent in agents.items():
            source_name = agent['source_dataset']
            if source_name not in {'swe_gym', 'multi_swe'}:
                continue
            if iid not in ready:
                missing[source_name] += 1
                continue
            identifier(iid)
            evaluator = evaluators[iid]
            original = evaluator['instance']
            if any(original[k] != agent[k] for k in ['instance_id', 'repo', 'base_commit']):
                raise ValueError('Agent/evaluator identity mismatch: ' + iid)
            image = ready[iid]
            if image['requested'] != agent['image_name']:
                raise ValueError('Ready image name mismatch: ' + iid)
            fields = ['instance_id', 'repo', 'base_commit', 'version', 'patch', 'test_patch',
                      'FAIL_TO_PASS', 'PASS_TO_PASS', 'eval_script', 'problem_statement', 'hints_text',
                      'number', 'language', 'language_group']
            evaluation = {k: original[k] for k in fields if k in original}
            evaluation.update(source_dataset=source_name, repo_dir=agent['repo_dir'])
            if source_name == 'multi_swe':
                evaluation['parser'] = runtime['parsers'].get(agent['repo'].lower())
                if not evaluation['parser']:
                    raise ValueError('No pinned Multi-SWE parser: ' + agent['repo'])
            path = target / (iid + '.evaluation.json')
            write_json(path, evaluation)
            path.chmod(0o444)
            instance = {k: agent[k] for k in ['instance_id', 'repo', 'base_commit', 'image_name',
                                             'source_dataset', 'language_group']}
            instance.update(problem_statement='\n\n'.join(x['content'] for x in agent['prompt']),
                hero_evaluation=file_reference(path),
                hero_runtime={"cwd": agent['repo_dir'],
                              "activation": "conda_testbed" if source_name == 'swe_gym' else 'none'},
                nas_image={**{k: image[k] for k in ['manifest', 'manifest_sha256', 'image_id', 'config_digest']},
                           "external_store": revision})
            rows.append({"benchmark": 'hero640', 'revision': revision, 'instance_id': iid,
                         'repo': agent['repo'], 'base_commit': agent['base_commit'],
                         'partition': 'train', 'instance': instance})
            counts[source_name] += 1
        # Validate the whole import before changing the shared catalog.
        from catalog.store import Task
        rows = [Task.model_validate(row).model_dump() for row in rows]
        keys = Catalog(root).register_tasks(rows)
        snapshot = {"schema_version": 1, "benchmark": 'hero640', 'revision': revision,
                    "tasks": dict(zip(keys, rows)), 'counts': dict(counts), 'missing_images': dict(missing),
                    'runtime': file_reference(Path(runtime_root) / 'publication.json'),
                    'image_stores': {revision: {'root': str(source / 'image_store'),
                                               'verification': 'published_sizes'}}}
        write_json(target / 'snapshot.json', snapshot)
    except BaseException:
        raise
    return {'snapshot_ref': str((target / 'snapshot.json').relative_to(root)),
            'ready_counts': dict(counts), 'missing_images': dict(missing), 'task_count': len(rows)}


def _rows(path):
    with Path(path).open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def execution_context(cfg, tasks):
    root = Path(cfg['project_root'])
    ref = cfg['benchmark'].get('snapshot_ref')
    if not ref:
        raise ValueError('HERO requires benchmark.snapshot_ref')
    path = (root / ref).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('HERO snapshot must be project-owned')
    snapshot = read_json(path)
    if snapshot.get('benchmark') != 'hero640':
        raise ValueError('Invalid HERO snapshot')
    for key, task in tasks.items():
        from catalog.store import Task
        published = snapshot['tasks'].get(key)
        if published is None or task != Task.model_validate(published).model_dump():
            raise ValueError('Task differs from published HERO snapshot')
        check_reference(task['instance']['hero_evaluation'])
    runtime_ref = snapshot['runtime']
    runtime = read_json(check_reference(runtime_ref))
    for item in runtime['files']:
        check_reference(item)
    value = {'benchmark': 'hero640', 'evaluator': 'hero-mixed-gold-v1',
             'runtime': runtime_ref, 'runtime_root': runtime['root'],
             'image_stores': snapshot['image_stores'], 'revision': snapshot['revision']}
    return {**value, 'context_sha256': hash_json(value)}
