"""HERO gold must distinguish real test failures from missing evidence."""
import subprocess
from types import SimpleNamespace

import pytest

from benchmark_evaluation.hero import instrument_gym, verdict
from core.io import read_json, write_json
from runtime.containers.policy import PrebuiltEnvironmentPolicy
from runtime.backends.registry import resolve


def row():
    return {'FAIL_TO_PASS': ['fix_test'], 'PASS_TO_PASS': ['regression']}


def test_zero_exit_without_tests_cannot_resolve():
    assert verdict(row(), {}, 0)['resolved'] is None
    assert verdict(row(), {'fix_test': 'PASSED'}, 0)['resolved'] is None
    assert verdict(row(), {'fix_test': 'PASSED', 'regression': 'PASSED'}, 0)['resolved'] is True


def test_negative_control_and_infrastructure_are_distinct():
    status = {'fix_test': 'FAILED', 'regression': 'PASSED'}
    assert verdict(row(), status, 1)['resolved'] is False
    assert verdict(row(), status, 124)['resolved'] is None
    assert verdict(row(), {'fix_test': 'PASSED', 'regression': 'SKIPPED'}, 0)['resolved'] is None


def test_gym_test_failure_is_not_hidden_by_final_reset():
    raw = "#!/bin/bash\nset -xo pipefail\ncat <<'EOF_114329324912'\npatch\nEOF_114329324912\nfalse\ntrue\n"
    script = instrument_gym(raw)
    result = subprocess.run(['bash'], input=script, text=True, capture_output=True)
    assert result.returncode == 1
    assert 'DYCON_TESTS_END:1' in result.stdout


def test_bad_test_patch_prevents_test_execution():
    raw = "#!/bin/bash\nfalse <<'EOF_114329324912'\npatch\nEOF_114329324912\necho unexpected\ntrue\n"
    result = subprocess.run(['bash'], input=instrument_gym(raw), text=True, capture_output=True)
    assert result.returncode != 0
    assert 'DYCON_TESTS_BEGIN' not in result.stdout


def test_hero_binding_uses_native_swe_without_rebinding_official():
    hero = resolve({'benchmark': {'backend': 'hero640'}, 'agent': {'backend': 'minisweagent'}})
    official = resolve({'benchmark': {'backend': 'swebench'}, 'agent': {'backend': 'minisweagent'}})
    assert hero.adapter == official.adapter == 'native_swe'
    assert hero.evaluator != official.evaluator
    assert official.evaluator == 'swebench-4.1.0'


def test_prebuilt_policy_needs_no_python_or_wheel_hashes(cfg, monkeypatch):
    monkeypatch.setattr('runtime.containers.policy.sha256', lambda p: pytest.fail('No wheel hashing'))
    policy = PrebuiltEnvironmentPolicy(cfg, {'cwd': '/home/junit5', 'activation': 'none'})
    assert policy.environment['cwd'] == '/home/junit5'
    assert policy.environment['wheelhouse'] is None
    assert policy.activation == ''
    assert 'python' not in policy.bootstrap('junit-team/junit5')
    assert 'PIP_CONSTRAINT' not in policy.variables()


def test_task_gold_prepare_has_no_rollout_dependency(tmp_path, monkeypatch):
    from benchmark_evaluation import hero
    from catalog.hero import file_reference
    path = tmp_path / 'evaluation.json'
    write_json(path, {'source_dataset': 'multi_swe', 'eval_script': 'test'})
    tasks = {'task': {'instance': {'hero_evaluation': file_reference(path)}}}
    cfg = {'benchmark': {'backend': 'hero640'}, 'selection_sha256': 'selection',
           'selection': {'tasks': tasks, 'task_keys': ['task']}}
    called = []
    def compile_scripts(*args):
        called.append(args)
        return [{'script': 'test'}]
    monkeypatch.setattr(hero, 'upstream', compile_scripts)
    result = hero.prepare({'config': cfg, 'run': tmp_path / 'run', 'plan': {'operation': 'harness'}})
    assert result['task_count'] == 1
    assert len(called) == 1
    assert read_json(tmp_path / 'run/harness/gold-plan.json')['canary_task_keys'] == ['task']


def test_external_store_requires_frozen_registration(tmp_path, monkeypatch):
    from runtime.images.nas import NasImageStore
    monkeypatch.setattr('os.path.ismount', lambda p: True)
    cfg = {'paths': {'nas_root': str(tmp_path)}}
    with pytest.raises(ValueError, match='not registered'):
        NasImageStore(cfg, {'external_store': 'unregistered'})


def test_metadata_reference_detects_changes_by_stat(tmp_path):
    from catalog.hero import file_reference, check_reference
    path = tmp_path / 'evaluation.json'
    path.write_text('old')
    ref = file_reference(path)
    path.write_text('changed')
    with pytest.raises(ValueError, match='changed'):
        check_reference(ref)


def test_external_store_uses_manifest_id_and_streams_without_layer_hashes(tmp_path, monkeypatch):
    import json
    from core.io import sha256
    from runtime.images.nas import NasImageStore
    monkeypatch.setattr('os.path.ismount', lambda p: True)
    shared = tmp_path / 'shared'
    manifest_id, config_id = 'sha256:' + 'a' * 64, 'sha256:' + 'b' * 64
    blobs = shared / 'blobs/sha256'
    blobs.mkdir(parents=True)
    manifest = {'schemaVersion': 2, 'mediaType': 'application/vnd.oci.image.manifest.v1+json',
                'config': {'digest': config_id, 'size': 2, 'mediaType': 'application/vnd.oci.image.config.v1+json'},
                'layers': []}
    (blobs / manifest_id[7:]).write_text(json.dumps(manifest))
    (blobs / config_id[7:]).write_text('{}')
    record = shared / 'images/task.json'
    write_json(record, {'manifest_digest': manifest_id, 'manifest_size': (blobs / manifest_id[7:]).stat().st_size,
                        'config': manifest['config'], 'deep_verified': True})
    cfg = {'paths': {'nas_root': str(tmp_path / 'owned')}, 'execution_context': {
        'image_stores': {'shared': {'root': str(shared), 'verification': 'published_sizes'}}}}
    store = NasImageStore(cfg, {'external_store': 'shared', 'manifest': 'images/task.json',
                               'manifest_sha256': sha256(record), 'image_id': manifest_id, 'config_digest': config_id})
    assert store.image_id == manifest_id
    assert store.deep is False
    monkeypatch.setattr('runtime.images.oci.sha256', lambda p: pytest.fail('No full blob hashing'))
    assert len(store.verify(deep=False)) == 2
    import io
    store.write_archive(io.BytesIO(), deep=False)


def test_snapshot_optional_defaults_match_canonical_catalog(tmp_path):
    from catalog.hero import execution_context, file_reference
    from catalog.store import Task
    metadata = tmp_path / 'evaluation.json'
    write_json(metadata, {})
    raw = {'benchmark': 'hero640', 'revision': 'ready', 'instance_id': 'org__repo-1',
           'repo': 'org/repo', 'base_commit': 'base', 'partition': 'train',
           'instance': {'instance_id': 'org__repo-1', 'repo': 'org/repo', 'base_commit': 'base',
                        'hero_evaluation': file_reference(metadata)}}
    runtime = tmp_path / 'publication.json'
    write_json(runtime, {'files': [], 'root': str(tmp_path)})
    snapshot = tmp_path / 'snapshot.json'
    write_json(snapshot, {'benchmark': 'hero640', 'revision': 'ready', 'tasks': {'key': raw},
                         'runtime': file_reference(runtime), 'image_stores': {}})
    cfg = {'project_root': str(tmp_path), 'benchmark': {'snapshot_ref': 'snapshot.json'}}
    context = execution_context(cfg, {'key': Task.model_validate(raw).model_dump()})
    assert context['evaluator'] == 'hero-mixed-gold-v1'


def test_no_review_uses_hero_multi_upstream_verdict(tmp_path):
    from benchmark_evaluation.hero import upstream_verdict
    task = {**row(), 'source_dataset': 'multi_swe'}
    result = upstream_verdict({}, task, {'returncode': 0, 'output': '+ cd /repo\n'},
                              tmp_path / 'log', 'gold')
    assert result['resolved'] is True
    assert result['parsed_expected_tests'] is False


def test_no_review_timeout_is_error_and_gym_uses_official_grader(tmp_path, monkeypatch):
    from benchmark_evaluation import hero
    task = {**row(), 'source_dataset': 'swe_gym', 'patch': 'gold patch'}
    with pytest.raises(RuntimeError, match='timed out'):
        hero.upstream_verdict({}, task, {'returncode': 124, 'output': ''}, tmp_path / 'log', 'gold')
    def grader(cfg, original, action, **kw):
        assert action == 'grade'
        assert original is task
        assert kw['patch'] == 'gold patch'
        return {'resolved': False, 'tests_status': {}}
    monkeypatch.setattr(hero, 'upstream', grader)
    assert hero.upstream_verdict({}, task, {'returncode': 0, 'output': ''},
                                tmp_path / 'log', 'gold')['resolved'] is False


def test_no_review_execution_exception_is_error(tmp_path):
    from benchmark_evaluation import hero
    from catalog.hero import file_reference
    metadata = tmp_path / 'evaluation.json'
    write_json(metadata, {})
    task = {'instance_id': 'org__repo-1', 'instance': {
        'source_dataset': 'multi_swe', 'hero_evaluation': file_reference(metadata)}}
    class Factory:
        def create(self, *args):
            raise RuntimeError('container execution failed')
    cfg = {'benchmark': {'hero_review_enabled': False}}
    result = hero._one(cfg, Factory(), tmp_path / 'run', tmp_path / 'output', 'task', task, 'gold')
    assert result['status'] == 'error'
    assert result['resolved'] is None
    assert result['review_enabled'] is False


def test_no_review_prepare_skips_extra_script_evidence_checks(tmp_path, monkeypatch):
    from benchmark_evaluation import hero
    from catalog.hero import file_reference
    path = tmp_path / 'evaluation.json'
    write_json(path, {'source_dataset': 'swe_gym'})
    cfg = {'benchmark': {'backend': 'hero640', 'hero_review_enabled': False},
           'selection_sha256': 'selection', 'selection': {'task_keys': ['task'], 'tasks': {
               'task': {'instance': {'hero_evaluation': file_reference(path)}}}}}
    monkeypatch.setattr(hero, 'upstream', lambda *a: [{'script': 'raw upstream script'}])
    monkeypatch.setattr(hero, 'instrument_gym', lambda *a: pytest.fail('Review is disabled'))
    result = hero.prepare({'config': cfg, 'run': tmp_path / 'run', 'plan': {'operation': 'harness'}})
    assert result['review_enabled'] is False
    assert read_json(tmp_path / 'run/harness/gold-plan.json')['review_enabled'] is False
