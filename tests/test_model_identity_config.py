from pathlib import Path

import yaml

from core.config import resolve
from core.model_identity import model_identity_verification_enabled


def test_model_identity_verification_is_enabled_by_default(cfg):
    cfg["model"].pop("verify_identity", None)
    assert model_identity_verification_enabled(cfg)


def test_model_identity_verification_can_be_disabled(tmp_path, cfg):
    raw = yaml.safe_load(Path(cfg["config_source"]).read_text())
    raw["model"]["verify_identity"] = False
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    resolved = resolve(path)
    assert resolved["model"]["verify_identity"] is False
    assert not model_identity_verification_enabled(resolved)


def test_legacy_config_without_switch_keeps_default_behavior(tmp_path, cfg):
    raw = yaml.safe_load(Path(cfg["config_source"]).read_text())
    raw["model"].pop("verify_identity", None)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    resolved = resolve(path)
    assert "verify_identity" not in resolved["model"]
    assert model_identity_verification_enabled(resolved)


def test_raw_logprobs_startup_honors_model_identity_switch(cfg, tmp_path, monkeypatch):
    import pytest
    from runtime.serving.manager import ServingManager
    cfg['capture'].update(enabled=True, logprobs={'enabled': True})
    cfg['serving']['management'] = 'external'
    cfg['steering']['enabled'] = False
    cfg.setdefault('parallel', {})['enabled'] = False
    monkeypatch.setattr('hidden.backends.vllm.engine.serving_interpreter', lambda cfg: Path('/usr/bin/python3'))
    cfg['model']['path'] = str(tmp_path / 'model')
    calls = []
    def describe(path):
        calls.append(path)
        return {'fingerprint': cfg['model']['fingerprint']}
    monkeypatch.setattr('core.model_identity.describe', describe)
    for enabled, expected_calls in [(False, 0), (True, 1)]:
        cfg['model']['verify_identity'] = enabled
        with pytest.raises(ValueError, match='Online capture requires managed serving'):
            ServingManager(cfg, tmp_path / str(enabled)).prepare()
        assert len(calls) == expected_calls
