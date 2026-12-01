"""Isolated calls into pinned upstream parsers (never imports into the runner)."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace


def namespace(name, path):
    # Upstream __init__ eagerly imports dataset collection/build/launch code.
    # Register only the package namespace; the actual parser modules are unmodified.
    module = ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module


def as_list(value):
    return json.loads(value) if isinstance(value, str) else list(value or [])


def invoke(payload):
    root = Path(payload['runtime_root'])
    sys.path.insert(0, str(root / 'python'))
    row = payload['instance']
    if row['source_dataset'] == 'swe_gym':
        namespace('swegym', root / 'gym/swegym')
        namespace('swegym.harness', root / 'gym/swegym/harness')
        if payload['action'] == 'script':
            if row.get('eval_script'):
                return {'script': row['eval_script']}
            from swegym.harness.constants import MAP_REPO_VERSION_TO_SPECS
            from swegym.harness.test_spec import make_eval_script_list
            spec = MAP_REPO_VERSION_TO_SPECS[row['repo'].lower()][row['version']]
            commands = make_eval_script_list(row, spec, 'testbed', row['repo_dir'],
                                            row['base_commit'], row['test_patch'])
            return {'script': '#!/bin/bash\nset -xo pipefail\n' + '\n'.join(commands) + '\n'}
        from swegym.harness.log_parsers import MAP_REPO_TO_PARSER
        if payload['action'] == 'grade':
            from swegym.harness.grading import get_eval_report
            spec = SimpleNamespace(instance_id=row['instance_id'],
                                   FAIL_TO_PASS=as_list(row['FAIL_TO_PASS']),
                                   PASS_TO_PASS=as_list(row['PASS_TO_PASS']))
            reports = get_eval_report(test_spec=spec,
                prediction={'instance_id': row['instance_id'], 'model_patch': payload['patch']},
                log_path=payload['log_path'], include_tests_status=True)
            return reports[row['instance_id']]
        status = MAP_REPO_TO_PARSER[row['repo'].lower()](payload['log'])
        return {'status': status}
    if row['source_dataset'] != 'multi_swe':
        raise ValueError('Unsupported HERO evaluation source')
    if payload['action'] == 'script':
        return {'script': row['eval_script']}
    package = root / 'multi/multi_swe_bench'
    namespace('multi_swe_bench', package)
    namespace('multi_swe_bench.harness', package / 'harness')
    module_name = row['parser']['module']
    for size in range(3, len(module_name.split('.'))):
        name = '.'.join(module_name.split('.')[:size])
        namespace(name, root / 'multi' / name.replace('.', '/'))
    module = importlib.import_module(module_name)
    cls = getattr(module, row['parser']['class'])
    from multi_swe_bench.harness.image import Config
    org, repo = row['repo'].split('/', 1)
    pr = SimpleNamespace(org=org, repo=repo, number=int(row.get('number') or row['instance_id'].rsplit('-', 1)[1]), tag='', number_interval='',
                         base=SimpleNamespace(sha=row['base_commit']), test_patch=row['test_patch'],
                         fix_patch=row['patch'])
    instance = cls(pr, Config(need_clone=False, global_env=None, clear_env=True))
    result = instance.parse_log(payload['log'])
    status = {x: 'PASSED' for x in result.passed_tests}
    status.update({x: 'SKIPPED' for x in result.skipped_tests})
    status.update({x: 'FAILED' for x in result.failed_tests})
    return {'status': status}


if __name__ == '__main__':
    payload = json.load(sys.stdin)
    if isinstance(payload['instance'], list):
        result = [invoke({**payload, 'instance': row}) for row in payload['instance']]
    else:
        result = invoke(payload)
    print('__DYCON_HERO_RESULT__' + json.dumps(result))
