"""Single mini rollout: native abort reaches agent termination before tool parsing."""
import copy
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("minisweagent")


@pytest.mark.parametrize("finish,completed", [("abort", True), ("tool_calls", True),
                                             ("length", False), ("tool_calls", False)])
@pytest.mark.parametrize("capture_enabled", [False, True])
def test_native_single_outcome_stops_agent_without_format_retry(
        cfg, tmp_path, monkeypatch, finish, completed, capture_enabled):
    from core.deadline import Deadline
    from rollout.agent import DurableAgent
    from rollout.model import make_model
    from rollout.retry import disposition

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    calls, owners = [], []
    loop = {"abort_completed": completed, "abort_requested": completed,
            "period_tokens": 12, "phase": "post_close"}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(self.path)
            if self.path.endswith("request-terminal"):
                assert self.headers["X-DyCon-Cancel-Token"] == "fixture-secret"
                assert body == owners[-1]
                result = {"owner": body, "finish_reason": finish, "reasoning_loop": loop}
            else:
                owners.append(copy.deepcopy(body["dycon_request_owner"]))
                if capture_enabled:
                    assert body["dycon_capture"]["api_attempt_id"] == owners[-1]["api_attempt_id"]
                message = {"role": "assistant", "content": "repeated output", "tool_calls": []}
                if finish == "tool_calls":
                    message["tool_calls"] = [{"id": "c", "type": "function", "function": {
                        "name": "bash", "arguments": json.dumps({} if completed else {"command": "submit"})}}]
                result = {"id": "fixture", "object": "chat.completion", "created": 1,
                    "model": "fixture", "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 64, "total_tokens": 84}}
            data = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    class Environment:
        executed = 0

        def get_template_vars(self):
            return {}

        def serialize(self):
            return {}

        def execute(self, action):
            from minisweagent.exceptions import Submitted
            self.executed += 1
            raise Submitted({"role": "exit", "content": "done",
                             "extra": {"exit_status": "Submitted", "submission": "patch"}})

    cfg["parallel"] = {"enabled": False, "branch_count": 1, "reasoning_loop": {"enabled": True}}
    cfg["capture"].update(enabled=capture_enabled, failure_policy="record_and_continue")
    capture = {"session_id": "s", "run_id": "run"} if capture_enabled else None
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    cfg["serving"]["base_url"] = f"http://127.0.0.1:{server.server_port}/v1/"
    runtime = {"request_control_enabled": True, "request_owner_run_id": "run",
               "execution_attempt_id": "exec", "cancel_token": "fixture-secret"}
    env = Environment()
    try:
        agent = DurableAgent(make_model(cfg, Deadline(), capture, runtime), env,
            system_template="system", instance_template="{{ task }}", step_limit=1,
            cost_limit=0, output_path=tmp_path / "trace.json")
        result = agent.run("task")
        expected = "reasoning_loop" if completed else ("Submitted" if finish == "tool_calls" else "LimitsExceeded")
        assert result["exit_status"] == expected
        assert calls == ["/v1/chat/completions", "/dycon/capture/engine/request-terminal"]
        assert env.executed == int(finish == "tool_calls" and not completed)
        assert owners[0]["terminal_summary_only"] is True
        assert owners[0]["request_role"] == "agent_decision"
        response = next(m for m in agent.messages if (m.get("extra") or {}).get("response"))
        assert response["extra"]["response"]["usage"]["completion_tokens"] == 64
        assert response["extra"]["request"]["model_fingerprint"] == "fixture-model"
        if completed:
            assert result["limit_reason"] == "native_reasoning_loop"
            assert response["extra"]["action_executed"] is False
            assert agent.n_consecutive_format_errors == 0
            cfg["execution"]["limits_retry"]["enabled"] = True
            assert disposition(cfg, result["exit_status"]) == "retry_pending"
        elif finish == "length":
            assert agent.n_consecutive_format_errors == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("enabled", [False, True])
def test_managed_single_loop_loads_plugin_without_capture(cfg, tmp_path, monkeypatch, enabled):
    from contextlib import nullcontext
    import socket
    from runtime.serving.manager import ServingManager

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"fixture"}')
    cfg["model"]["path"] = str(model)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cfg["serving"].update(management="managed", base_url=f"http://127.0.0.1:{port}/v1")
    cfg["parallel"] = {"enabled": False, "reasoning_loop": {"enabled": enabled}}
    monkeypatch.setenv("DYCON_EXECUTION_RUN", "/runs/fixture-run")
    monkeypatch.setattr("hidden.backends.vllm.engine.serving_interpreter", lambda cfg: "/usr/bin/python3")
    monkeypatch.setattr("runtime.serving.manager.subprocess.run", lambda *a, **kw: None)
    monkeypatch.setattr("runtime.serving.manager.sha256", lambda *a: "fixture")
    monkeypatch.setattr("runtime.serving.manager.cuda_visible_devices", lambda *a: "0")
    monkeypatch.setattr("runtime.serving.manager.reserve_serving_devices", lambda *a, **kw: nullcontext({"device_kind": "gpu"}))
    monkeypatch.setattr("rollout.model._reasoning_marker_ids", lambda *a: (10, 11))
    manager = ServingManager(cfg, tmp_path / "serving")
    try:
        manager.prepare()
        env = manager._launch[2]
        assert env["VLLM_PLUGINS"] == ("dycon_capture" if enabled else "")
        if enabled:
            assert env["DYCON_REQUEST_CONTROL_ONLY"] == "1"
            assert env["DYCON_CAPTURE_CLOSE_IDS"] == "[11]"
        assert env["DYCON_CANCEL_OWNER_RUN"] == "fixture-run"
        assert manager.runtime["request_control_enabled"] == enabled
    finally:
        if manager.device_reservation is not None:
            manager.device_reservation.__exit__(None, None, None)
