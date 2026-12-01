"""Capture storage budgets reach native RPCs, including explicit unlimited mode."""
import asyncio
import sys
from types import ModuleType, SimpleNamespace

import pytest

from core.config import VLLMHidden
from runtime.serving.vllm_plugin import DyConCapturePlugin


@pytest.mark.parametrize("budget", [None, 268435456])
def test_capture_budget_schema_accepts_unlimited_and_preserves_finite(budget):
    assert VLLMHidden(capture_budget_bytes=budget).capture_budget_bytes == budget


@pytest.mark.parametrize("budget", [0, -1])
def test_capture_budget_schema_rejects_invalid_limits(budget):
    with pytest.raises(ValueError):
        VLLMHidden(capture_budget_bytes=budget)


@pytest.mark.parametrize("wire,expected", [(None, 268435456), ("null", None), ("536870912", 536870912)])
def test_online_capture_start_rpc_receives_budget(monkeypatch, wire, expected):
    from hidden.backends.vllm.capture import native_layers

    if wire is None:
        monkeypatch.delenv("DYCON_CAPTURE_BUDGET_BYTES", raising=False)
    else:
        monkeypatch.setenv("DYCON_CAPTURE_BUDGET_BYTES", wire)
    capture = ModuleType("vllm.capture")
    capture.SelectSpec = object
    vllm = ModuleType("vllm")
    vllm.capture = capture
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.capture", capture)
    calls = []

    class Started(Exception):
        pass

    class Engine:
        vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=1))
        model_config = SimpleNamespace(hf_text_config=SimpleNamespace(num_hidden_layers=2))

        async def collective_rpc(self, method, args=(), kwargs=None):
            calls.append((method, args, kwargs))
            if method == "start_capture":
                raise Started()

    plugin = DyConCapturePlugin.__new__(DyConCapturePlugin)
    plugin.control_only = False
    plugin.control_url = "http://127.0.0.1:1"
    plugin.layers = [0]
    plugin.parallel_options = {}
    plugin.select = {"phase": "decode"}
    with pytest.raises(Started):
        asyncio.run(plugin.init_state(Engine(), None, None))
    method, args, opts = calls[-1]
    assert method == "start_capture"
    assert args == ("tact_states",)
    assert opts["budget_bytes"] == expected
    assert opts["device_budget_bytes"] == expected
    assert opts["layers"] == native_layers([0], 2)


def test_unlimited_capture_budget_can_revise_existing_run(cfg):
    from application.execution.config_revision import revise_config
    from application.execution.run_plan import load_plan
    from tests.test_capture_budget_revision import make_run

    make_run(cfg)
    revise_config(cfg["project_root"], "budget-test", revision_id="unlimited",
                  updates={"hidden.vllm.capture_budget_bytes": None},
                  reason="Disable capture storage limit")
    value = load_plan(cfg["project_root"], "budget-test")["config"]
    assert value["hidden"]["vllm"]["capture_budget_bytes"] is None


def test_logprob_only_plugin_installs_native_receipts_without_hidden_rpcs(monkeypatch):
    plugin = DyConCapturePlugin.__new__(DyConCapturePlugin)
    plugin.capture_hidden_states = False
    plugin.control_only = False
    plugin.control_url = "http://127.0.0.1:1"
    attached = []
    monkeypatch.setattr(plugin, "_attach_admission", lambda: attached.append(plugin.engine))
    engine = object()  # No hidden RPC or layer attributes exist on this engine.

    async def exercise():
        await plugin.init_state(engine, None, None)
        await plugin.drain_once()

    asyncio.run(exercise())
    assert attached == [engine]
