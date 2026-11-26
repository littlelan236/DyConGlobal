"""Native SWE gold replay for published HERO SWE-Gym and Multi-SWE tasks."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import time

from catalog.hero import check_reference
from core.io import hash_json, identifier, now, read_json, write_json
from core.locking import exclusive_evaluation, file_lock
from runtime.containers.factory import ContainerFactory, TaskContext

POLICY = 'hero-mixed-gold-v1'


def upstream(cfg, row, action, log='', **kwargs):
    payload = {'runtime_root': cfg['execution_context']['runtime_root'],
               'instance': row, 'action': action, 'log': log, **kwargs}
    completed = subprocess.run([sys.executable, '-m', 'benchmark_evaluation.hero_worker'],
        input=json.dumps(payload), text=True, capture_output=True,
        cwd=cfg['project_root'], timeout=45)
    marker = '__DYCON_HERO_RESULT__'
    if completed.returncode or marker not in completed.stdout:
        raise RuntimeError('Pinned HERO evaluator failed: ' + completed.stderr[-2500:])
    return json.loads(completed.stdout.rsplit(marker, 1)[1])


def test_names(value):
    result = json.loads(value) if isinstance(value, str) else value
    if not isinstance(result, list) or any(not isinstance(x, str) for x in result):
        raise ValueError('Expected a list of test names')
    return result


def review_enabled(cfg):
    return cfg.get('benchmark', {}).get('hero_review_enabled', True)


def upstream_verdict(cfg, row, execution, log_path, mode):
    """Return the source grader's verdict; execution exceptions stay errors."""
    if execution['returncode'] in {124, 137, 143}:
        raise RuntimeError('Evaluation timed out or was killed: ' + str(execution['returncode']))
    if row['source_dataset'] == 'swe_gym':
        report = upstream(cfg, row, 'grade', log_path=str(log_path.resolve()),
                          patch=row['patch'] if mode == 'gold' else '')
    else:
        from benchmark_evaluation.hero_upstream import prebuilt_report_from_log
        report = prebuilt_report_from_log(row, execution['output'], execution['returncode'])
    return report


def verdict(row, status, returncode):
    """A zero exit code cannot substitute for expected test observations."""
    f2p = test_names(row['FAIL_TO_PASS'])
    p2p = test_names(row['PASS_TO_PASS'])
    required = set(f2p + p2p)
    missing = sorted(required - status.keys())
    failed = sorted(x for x in required if status.get(x) in {'FAILED', 'ERROR'})
    passed = {'PASSED', 'XFAIL'}
    if returncode in {124, 137, 143}:
        resolved, reason = None, 'execution_timeout_or_killed'
    elif failed:
        resolved, reason = False, 'expected_tests_failed'
    elif not f2p or missing or any(status[x] not in passed for x in required):
        resolved, reason = None, 'expected_test_evidence_incomplete'
    elif returncode != 0:
        resolved, reason = None, 'nonzero_execution_with_passing_expected_tests'
    else:
        resolved, reason = True, 'all_expected_tests_passed'
    return {'resolved': resolved, 'reason': reason, 'returncode': returncode,
            'expected_count': len(required), 'parsed_expected_count': len(required) - len(missing),
            'missing_tests': missing, 'failed_tests': failed}


def prepare(loaded):
    if loaded['plan']['operation'] != 'harness':
        raise ValueError('Task gold preparation requires a harness run')
    cfg, run = loaded['config'], loaded['run']
    if cfg.get('benchmark', {}).get('backend') != 'hero640':
        raise ValueError('Task gold is currently supported for HERO native SWE only')
    tasks = cfg['selection']['tasks']
    canaries = {}
    rows = []
    for key in cfg['selection']['task_keys']:
        task = tasks[key]
        row = read_json(check_reference(task['instance']['hero_evaluation']))
        # Compile every script before any image import; no dependency metadata fetching.
        rows.append(row)
        family = ('gym_extended' if row.get('eval_script') else 'gym_traditional') if (
            row['source_dataset'] == 'swe_gym') else 'multi'
        canaries.setdefault(family, key)
    scripts = upstream(cfg, rows, 'script')
    for row, compiled in zip(rows, scripts):
        if row['source_dataset'] == 'swe_gym' and review_enabled(cfg):
            instrument_gym(compiled['script'])
    request = {'schema_version': 1, 'mode': 'gold', 'eval_id': 'gold', 'policy': POLICY,
               'selection_sha256': cfg['selection_sha256'], 'canary_task_keys': list(canaries.values())}
    if not review_enabled(cfg):
        request['review_enabled'] = False
    path = run / 'harness/gold-plan.json'
    with file_lock(run / 'harness/prepare.lock', nonblocking=True):
        if path.exists() and read_json(path) != request:
            raise ValueError('Gold selection is already frozen')
        write_json(path, request)
    return {'run_id': run.name, 'task_count': len(tasks), 'baseline_canaries': len(canaries),
            'review_enabled': review_enabled(cfg),
            'plan': str(path), 'start': f'dycon run start {run.name} --detach'}


def put_file(container, path, content):
    data = content.encode()
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode='w') as tar:
        info = tarfile.TarInfo(Path(path).name)
        info.size = len(data)
        info.mode = 0o600
        tar.addfile(info, io.BytesIO(data))
    stream.seek(0)
    if not container.put_archive(str(Path(path).parent), stream.read()):
        raise RuntimeError('Container file transfer failed: ' + path)


def instrument_gym(script):
    """Expose upstream test-patch application and actual test command exit codes."""
    lines = script.splitlines()
    # Pinned SWE-Gym scripts place the test command after this unique heredoc.
    delimiter = 'EOF_114329324912'
    positions = [i for i, line in enumerate(lines) if line == delimiter]
    if len(positions) != 1 or positions[0] + 1 >= len(lines):
        raise ValueError('Unrecognized SWE-Gym test command boundary')
    end = positions[0]
    lines[end + 1:end + 1] = [
        'dycon_patch_rc=$?',
        'if [ "$dycon_patch_rc" -ne 0 ]; then exit "$dycon_patch_rc"; fi',
        'echo DYCON_TESTS_BEGIN',
    ]
    # Remaining upstream commands reset test files after the one-line test command.
    test_end = end + 5
    lines[test_end:test_end] = ['dycon_test_rc=$?', 'echo DYCON_TESTS_END:$dycon_test_rc',
                                'exit "$dycon_test_rc"']
    return '\n'.join(lines) + '\n'


def _one(cfg, factory, run, output, key, task, mode):
    instance = task['instance']
    iid = task['instance_id']
    directory = output / 'subjects' / mode / iid
    report_path = directory / 'report.json'
    review = review_enabled(cfg)
    if report_path.exists():
        saved = read_json(report_path)
        if saved.get('policy') != POLICY or saved.get('mode') != mode:
            raise ValueError('Existing gold result identity differs')
        if saved.get('review_enabled', True) != review:
            raise ValueError('Existing gold result uses another review mode')
        return saved
    directory.mkdir(parents=True, exist_ok=True)
    result = {'instance_id': iid, 'task_key': key, 'source_dataset': instance['source_dataset'],
              'mode': mode, 'policy': POLICY, 'resolved': None,
              'status': 'Review' if review else 'error', 'review_enabled': review, 'started_at': now()}
    container = None
    started = time.monotonic()
    try:
        row = read_json(check_reference(instance['hero_evaluation']))
        context = TaskContext(run.name, iid, output.name + '-' + mode, 'harness', directory)
        container = factory.create(instance, context)
        container.start()
        # Preserve image-specific dependency adjustments. The source base is bound
        # by the publication; record HEAD rather than resetting away those adjustments.
        before = factory.execute(container, 'git rev-parse HEAD; git diff --stat', 20)
        (directory / 'repository-before.log').write_text(before['output'])
        if before['returncode']:
            raise RuntimeError('Published image repository is unavailable')
        if mode == 'gold':
            if not row.get('patch', '').strip():
                raise ValueError('Gold patch is empty')
            put_file(container, '/tmp/dycon-gold.patch', row['patch'])
            applied = factory.execute(container, 'git apply --whitespace=nowarn /tmp/dycon-gold.patch', 30)
            (directory / 'patch-apply.log').write_text(applied['output'])
            if applied['returncode']:
                raise RuntimeError('Gold patch apply failed')
        script = upstream(cfg, row, 'script')['script']
        if row['source_dataset'] == 'swe_gym':
            if review:
                script = instrument_gym(script)
        elif review:
            # This official test runner applies its own test patch exactly once.
            inspected = factory.execute(container, 'cat /home/test-run.sh', 15)
            (directory / 'test-run.sh').write_text(inspected['output'])
            if inspected['returncode']:
                raise ValueError('Published Multi-SWE test runner is missing')
            import re
            if re.search(r'git\s+(?:reset\s+--hard|checkout|switch|restore)', inspected['output']):
                raise ValueError('Multi-SWE test runner may discard the submitted patch; review its script')
            if '/home/test.patch' not in inspected['output']:
                raise ValueError('Multi-SWE runner test-patch application is not recognized')
            put_file(container, '/home/test.patch', row['test_patch'])
            script = 'echo DYCON_TESTS_BEGIN\n' + script + '\n'
        (directory / 'eval.sh').write_text(script)
        put_file(container, '/tmp/dycon-eval.sh', script)
        execution = factory.execute(container, 'bash /tmp/dycon-eval.sh',
                                    cfg['timeouts']['evaluation_seconds'])
        log = execution['output']
        (directory / 'test_output.txt').write_text(log)
        if review:
            parsed = upstream(cfg, row, 'parse', log)['status']
            judgement = verdict(row, parsed, execution['returncode'])
            write_json(directory / 'test-status.json', parsed)
            result.update(judgement, parsed_test_count=len(parsed),
                          status='completed' if judgement['resolved'] is not None else 'Review')
        else:
            report = upstream_verdict(cfg, row, execution, directory / 'test_output.txt', mode)
            write_json(directory / 'upstream-report.json', report)
            result.update(status='completed', resolved=bool(report['resolved']),
                          reason='upstream_grading', returncode=execution['returncode'])
    except Exception as exc:
        result.update(reason='infrastructure_or_unqualified_evaluation' if review else 'execution_error',
                      error=repr(exc)[:3000])
    finally:
        if container is not None:
            try:
                factory.close(container)
            except Exception as exc:
                result.update(cleanup_error=repr(exc), status='Review' if review else 'error', resolved=None)
        result.update(finished_at=now(), elapsed_seconds=time.monotonic() - started)
        write_json(report_path, result)
    return result


@exclusive_evaluation
def evaluate(cfg, run, eval_id, gold=False, incremental=False):
    if not gold or incremental:
        raise ValueError('HERO qualification currently requires explicit task gold mode')
    run = Path(run)
    request = read_json(run / 'harness/gold-plan.json')
    if request['selection_sha256'] != cfg['selection_sha256'] or eval_id != request['eval_id']:
        raise ValueError('Gold request differs from the frozen task selection')
    if request.get('review_enabled', True) != review_enabled(cfg):
        raise ValueError('Gold review mode differs from the frozen request')
    runtime = read_json(check_reference(cfg['execution_context']['runtime']))
    for ref in runtime['files']:
        check_reference(ref)
    output = run / 'harness/evaluations' / identifier(eval_id)
    output.mkdir(parents=True, exist_ok=True)
    identity = {'policy': POLICY, 'selection_sha256': cfg['selection_sha256'],
                'execution_context': cfg['execution_context'], 'mode': 'gold'}
    if not review_enabled(cfg):
        identity['review_enabled'] = False
    receipt = output / 'identity.json'
    if receipt.exists() and read_json(receipt) != identity:
        raise ValueError('Evaluation identity changed')
    write_json(receipt, identity)
    factory = ContainerFactory(cfg)
    tasks = cfg['selection']['tasks']
    outcomes = []
    baselines = []
    status_path = run / 'harness/status.json'

    def publish(stage):
        counts = Counter('resolved' if x['resolved'] is True else 'unresolved'
                         if x['resolved'] is False else x['status'] for x in outcomes)
        value = {'run_id': run.name, 'eval_id': eval_id, 'stage': stage, 'policy': POLICY,
                 'task_count': len(tasks), 'gold_finished': len(outcomes), 'gold_counts': dict(counts),
                 'baseline_finished': len(baselines), 'updated_at': now(), 'output': str(output)}
        value['review_enabled'] = review_enabled(cfg)
        write_json(status_path, value)
        write_json(run / 'status.json', value)
        return value

    publish('gold_running')
    try:
        # Negative controls run in fresh containers, separate from gold replay.
        for key in request['canary_task_keys']:
            if (run / 'execution/cancel-request.json').exists():
                return publish('cancelled')
            baselines.append(_one(cfg, factory, run, output, key, tasks[key], 'baseline'))
            publish('gold_running')
        def work(key):
            if (run / 'execution/cancel-request.json').exists():
                return None
            return _one(cfg, factory, run, output, key, tasks[key], 'gold')
        with ThreadPoolExecutor(max_workers=cfg['execution']['harness_workers']) as pool:
            pending = {pool.submit(work, key): key for key in cfg['selection']['task_keys']}
            for future in as_completed(pending):
                result = future.result()
                if result is not None:
                    outcomes.append(result)
                publish('gold_running')
        controls = {row['instance_id']: row for row in baselines}
        control_summary = {row['instance_id']: {'baseline_resolved': controls[row['instance_id']]['resolved'],
            'gold_resolved': row['resolved'], 'qualified': controls[row['instance_id']]['resolved'] is False
                and row['resolved'] is True} for row in outcomes if row['instance_id'] in controls}
        write_json(output / 'controls.json', control_summary)
        stage = 'completed' if len(outcomes) == len(tasks) else 'cancelled'
        summary = publish(stage)
        write_json(output / 'summary.json', summary)
        from catalog.hero import file_reference
        write_json(output / 'evaluation-receipt.json', {
            'schema_version': 1, 'run_id': run.name, 'eval_id': eval_id, 'policy': POLICY,
            'review_enabled': review_enabled(cfg),
            'selection_sha256': cfg['selection_sha256'], 'finished_at': now(),
            'reports': [file_reference(output / 'subjects' / mode / row['instance_id'] / 'report.json')
                        for mode, results in [('gold', outcomes), ('baseline', baselines)] for row in results]})
        return summary
    except BaseException:
        publish('interrupted')
        raise
    finally:
        factory.cleanup_owned(run.name)
