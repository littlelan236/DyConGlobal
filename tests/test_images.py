import threading
import time
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

docker = pytest.importorskip("docker")
from core.io import read_json, write_json
from runtime.images.nas import ImageLeaseManager


class Images:
    def __init__(self):
        self.ids = set()
        self.removed = []

    def get(self, image_id):
        if image_id not in self.ids:
            raise docker.errors.ImageNotFound(image_id)
        return SimpleNamespace(id=image_id)

    def remove(self, image_id, force=False):
        self.ids.discard(image_id)
        self.removed.append(image_id)


class Client:
    def __init__(self, root):
        self.images = Images()
        self.containers = SimpleNamespace(list=lambda **kwargs: [])
        self.root = root

    def info(self):
        return {"ID": "test-daemon", "DockerRootDir": str(self.root)}


def store(i):
    return SimpleNamespace(image_id="sha256:" + f"{i:064x}", record={"compressed_bytes": 1})


def test_preexisting_image_is_never_enrolled_or_removed(cfg):
    client = Client(cfg["project_root"])
    manager = ImageLeaseManager(cfg, client)
    image = store(1)
    client.images.ids.add(image.image_id)
    with manager.lease(image):
        pass
    assert manager.cleanup() == {}
    assert client.images.removed == []


def test_nas_loads_ignore_legacy_slot_limit(cfg, monkeypatch):
    cfg["images"]["load_workers"] = 1  # NAS imports have no slot admission limit.
    client = Client(cfg["project_root"])
    manager = ImageLeaseManager(cfg, client)
    lock = threading.Lock()
    active = 0
    peak = 0
    barrier = threading.Barrier(4, timeout=3)

    def load(image):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(active, peak)
        barrier.wait()
        time.sleep(0.02)
        client.images.ids.add(image.image_id)
        with lock:
            active -= 1

    monkeypatch.setattr(manager, "_load", load)

    def worker(i):
        with manager.lease(store(i)):
            pass

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker, range(1, 5)))
    assert peak == 4
    assert len(client.images.removed) == 4


def test_same_image_loaded_once_and_lease_blocks_cleanup(cfg, monkeypatch):
    client = Client(cfg["project_root"])
    manager = ImageLeaseManager(cfg, client)
    loads = []

    def load(image):
        loads.append(image.image_id)
        client.images.ids.add(image.image_id)

    monkeypatch.setattr(manager, "_load", load)
    barrier = threading.Barrier(4, timeout=3)

    def worker(i):
        with manager.lease(store(1)):
            barrier.wait()
            assert manager.cleanup(store(1).image_id).get(store(1).image_id) == "leased"

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker, range(4)))
    assert len(loads) == 1
    assert client.images.removed == [store(1).image_id]


def test_crashed_reservation_recovered(cfg):
    manager = ImageLeaseManager(cfg, Client(cfg["project_root"]))
    write_json(
        manager.state / "journal.json",
        {"images": {}, "reservations": {"dead": {"bytes": 9999999, "pid": 99999999, "owner": "dead"}}},
    )
    with manager._reservation(1):
        assert "dead" not in read_json(manager.state / "journal.json")["reservations"]
    assert read_json(manager.state / "journal.json")["reservations"] == {}


@pytest.mark.parametrize("mode", ["success", "early_exit", "timeout", "nonzero", "spawn_error"])
def test_load_diagnostics_survive_process_failures(cfg, monkeypatch, mode):
    """Exercise real pipes and the timeout callback without starting Docker."""
    client = Client(cfg["project_root"])
    manager = ImageLeaseManager(cfg, client)
    image = store(1)
    manager.cfg["image_events_path"] = str(manager.state / "events.jsonl")
    if mode == "timeout":
        manager.options["load_seconds"] = 0.2
    scripts = {
        "success": "import sys; sys.stdin.buffer.read(); print('loaded', flush=True)",
        "early_exit": "import sys; print('load rejected', flush=True); sys.exit(7)",
        "timeout": "import time; time.sleep(30)",
        "nonzero": "import sys; sys.stdin.buffer.read(); sys.exit(7)",
    }
    real_popen = subprocess.Popen
    processes = []

    def launch(*args, **kwargs):
        if mode == "spawn_error":
            raise FileNotFoundError("docker executable missing")
        proc = real_popen([sys.executable, "-c", scripts[mode]], **kwargs)
        processes.append(proc)
        return proc

    def write_archive(stream):
        if mode in {"early_exit", "timeout"}:
            processes[-1].wait(timeout=5)
        stream.write(b"x" * (128 * 1024))

    image.write_archive = write_archive
    monkeypatch.setattr("runtime.images.nas.subprocess.Popen", launch)
    if mode == "success":
        manager._load(image)
        manager._load(image)  # Repeated image loads must not overwrite evidence.
    else:
        error = {
            "early_exit": BrokenPipeError, "timeout": BrokenPipeError,
            "nonzero": RuntimeError, "spawn_error": FileNotFoundError,
        }[mode]
        with pytest.raises(error) as caught:
            manager._load(image)
        assert any("NAS image load log:" in note for note in caught.value.__notes__)
    receipts = [read_json(f) for f in manager.state.glob("*.load.timing.json")]
    assert len(receipts) == (2 if mode == "success" else 1)
    assert len(list(manager.state.glob("*.load.log"))) == len(receipts)
    for receipt in receipts:
        assert receipt["deep_verification"] is False
        assert receipt["import_authentication"] is False
        assert receipt["timed_out"] is (mode == "timeout")
        assert receipt["finished_at"] >= receipt["started_at"]
        assert receipt["seconds"] >= 0
        if mode == "success":
            assert receipt["stage"] == "complete"
            assert receipt["returncode"] == 0
            assert "error_type" not in receipt
        else:
            assert receipt["error_type"] == error.__name__
            assert receipt["stage"] == {
                "early_exit": "streaming_archive", "timeout": "streaming_archive",
                "nonzero": "load_result", "spawn_error": "starting_docker",
            }[mode]
            assert receipt["returncode"] == {
                "early_exit": 7, "timeout": -9, "nonzero": 7, "spawn_error": None,
            }[mode]
    events = [json.loads(line) for line in (manager.state / "events.jsonl").read_text().splitlines()]
    assert len(events) == len(receipts)
    assert all(row["event"] == ("loaded" if mode == "success" else "load_failed") for row in events)


def test_image_reservation_accepts_unlimited_shared_budget(cfg):
    manager = ImageLeaseManager(cfg, Client(cfg["project_root"]))
    manager.options["max_reserved_bytes"] = None
    with manager._reservation(1):
        assert read_json(manager.state / "journal.json")["reservations"]

def test_successful_load_does_not_check_expected_image_id(cfg, monkeypatch):
    import io
    manager = ImageLeaseManager(cfg, Client(cfg['project_root']))
    image = store(1)
    image.write_archive = lambda stream: None
    class Process:
        stdin = io.BytesIO()
        pid = 1
        returncode = 0
        def wait(self):
            return self.returncode
        def poll(self):
            return self.returncode
        def kill(self):
            self.returncode = -9
    monkeypatch.setattr('subprocess.Popen', lambda *a, **kw: Process())
    monkeypatch.setattr(manager, '_exists', lambda image_id: pytest.fail('Post-load identity check removed'))
    manager._load(image)


def test_failed_docker_load_still_reports_command_error(cfg, monkeypatch):
    import io
    manager = ImageLeaseManager(cfg, Client(cfg['project_root']))
    image = store(1)
    image.write_archive = lambda stream: None
    class Process:
        stdin = io.BytesIO()
        pid = 1
        returncode = 1
        def wait(self):
            return self.returncode
        def poll(self):
            return self.returncode
        def kill(self):
            self.returncode = -9
    monkeypatch.setattr('subprocess.Popen', lambda *a, **kw: Process())
    with pytest.raises(RuntimeError, match='docker load failed'):
        manager._load(image)


def test_local_image_store_requires_explicit_opt_in(tmp_path):
    from runtime.images.nas import NasImageStore
    reference = {"store": "images", "manifest": "missing.json", "manifest_sha256": "0" * 64}
    cfg = {"paths": {"nas_root": str(tmp_path)}, "environment": {"variables": {}}}
    with pytest.raises(ValueError, match="mounted filesystem"):
        NasImageStore(cfg, reference)
    cfg["environment"]["variables"]["DYCON_LOCAL_IMAGE_STORE"] = "1"
    with pytest.raises(FileNotFoundError):
        NasImageStore(cfg, reference)
