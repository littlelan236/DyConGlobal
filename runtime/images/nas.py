"""Streaming NAS OCI imports without import-time authentication."""

from __future__ import annotations

import fcntl
import io
import json
import logging
import os
import shutil
import subprocess
import tarfile
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from core.io import hash_json, read_json, sha256, write_json
from core.locking import file_lock


class NasImageStore:
    def __init__(self, cfg, reference):
        self.cfg = cfg
        self.reference = reference
        nas = Path(cfg["paths"]["nas_root"]).resolve()
        local_store = cfg.get("environment", {}).get("variables", {}).get("DYCON_LOCAL_IMAGE_STORE") == "1"
        if not local_store and not any(mount != Path("/") and os.path.ismount(mount) for mount in [nas, *nas.parents]):
            raise ValueError("Configured NAS namespace is not on a mounted filesystem")
        if local_store and not nas.is_dir():
            raise ValueError("Configured local image store does not exist")
        external = reference.get("external_store")
        if external:
            registered = cfg.get("execution_context", {}).get("image_stores", {}).get(external)
            if not registered or registered.get("verification") != "published_sizes":
                raise ValueError("External image store is not registered in the frozen execution context")
            self.root = Path(registered["root"]).resolve()
            if self.root == Path("/") or not self.root.is_dir():
                raise ValueError("Invalid external image store root")
        else:
            self.root = (nas / reference["store"]).resolve()
        path = (self.root / reference["manifest"]).resolve()
        if (not external and not self.root.is_relative_to(nas)) or not path.is_relative_to(self.root):
            raise ValueError("NAS image path escapes configured namespace")
        if sha256(path) != reference["manifest_sha256"]:
            raise ValueError("NAS manifest checksum mismatch")
        self.record = read_json(path)
        self.manifest_digest = self.record["manifest_digest"]
        self.image_id = self.manifest_digest
        self.blob(self.manifest_digest)
        if reference.get("image_id", self.manifest_digest) != self.manifest_digest:
            raise ValueError("NAS image digest mismatch")
        self.deep = not bool(external)
        if external and not self.record.get("deep_verified"):
            raise ValueError("External store requires a provider-verified published image")

    def identity(self):
        return {
            "image_id": self.image_id,
            "requested": self.record.get("requested"),
            "repo_digests": self.record.get("repo_digests", []),
            "nas_manifest_sha256": self.reference["manifest_sha256"],
        }

    def blob(self, digest):
        if not isinstance(digest, str) or len(digest) != 71 or not digest.startswith("sha256:"):
            raise ValueError("Only SHA256 OCI descriptors are supported")
        int(digest[7:], 16)
        path = (self.root / "blobs/sha256" / digest[7:]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("OCI blob escapes store")
        return path

    def verify(self, deep=False):
        from runtime.images.oci import descriptor_graph

        manifest = read_json(self.blob(self.image_id))
        root = {
            "digest": self.image_id,
            "size": self.record["manifest_size"],
            "mediaType": manifest["mediaType"],
        }
        return descriptor_graph(self.root / "blobs/sha256", root, deep=deep)

    def write_archive(self, stream):
        from runtime.images.oci import descriptor_graph

        manifest = read_json(self.blob(self.image_id))
        descriptor = {
            "mediaType": manifest["mediaType"],
            "digest": self.image_id,
            "size": self.record["manifest_size"],
        }
        descriptors = descriptor_graph(self.root / "blobs/sha256", descriptor, validate=False)
        entries = {
            "oci-layout": {"imageLayoutVersion": "1.0.0"},
            "index.json": {"schemaVersion": 2, "manifests": [descriptor]},
        }
        with tarfile.open(fileobj=stream, mode="w|") as tar:
            for name, value in entries.items():
                data = json.dumps(value).encode()
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            seen = set()
            for d in descriptors:
                if d["digest"] in seen:
                    continue
                seen.add(d["digest"])
                info = tarfile.TarInfo("blobs/sha256/" + d["digest"][7:])
                with self.blob(d["digest"]).open("rb") as f:
                    # Tar needs the actual byte count; no descriptor comparison.
                    info.size = os.fstat(f.fileno()).st_size
                    tar.addfile(info, f)


class ImageLeaseManager:
    def __init__(self, cfg, client):
        self.cfg, self.client = cfg, client
        info = client.info()
        self.docker_root = Path(info["DockerRootDir"])
        self.state = Path(cfg["project_root"]) / "state/images"
        self.state.mkdir(parents=True, exist_ok=True)
        self.options = cfg["images"]
        self.daemon_key = str(info.get("ID", "unknown"))[:24]
        self.daemon_key = hash_json({"id": info.get("ID"), "root": str(self.docker_root)})[:24]
        self.state = self.state / self.daemon_key
        self.state.mkdir(exist_ok=True)

    def lifecycle_event(self, event, image_id, **extra):
        path = self.cfg.get("image_events_path")
        if path:
            from core.io import now

            with file_lock(Path(path).with_suffix(".lock")):
                with Path(path).open("a") as out:
                    out.write(json.dumps({"at": now(), "event": event, "image_id": image_id, **extra}) + "\n")

    def _read(self):
        p = self.state / "journal.json"
        return read_json(p) if p.exists() else {"images": {}, "reservations": {}}

    def _save(self, value):
        self.state.mkdir(parents=True, exist_ok=True)
        write_json(self.state / "journal.json", value)

    @contextmanager
    def _reservation(self, estimate):
        from core.disk_budget import DiskBudget

        disk = DiskBudget(
            self.cfg["project_root"], self.docker_root, 2**63 - 1
        )
        shared_token = "image:" + uuid.uuid4().hex
        token = uuid.uuid4().hex
        deadline = time.monotonic() + self.options["admission_seconds"]
        while True:
            with file_lock(self.state / "journal.lock"):
                state = self._read()
                for key, r in list(state["reservations"].items()):
                    if _owner(r["pid"]) != r.get("owner"):
                        state["reservations"].pop(key)
                reserved = sum(x["bytes"] for x in state["reservations"].values())
                free = shutil.disk_usage(self.docker_root).free
                max_reserved_bytes = self.options["max_reserved_bytes"]
                if (
                    (max_reserved_bytes is None or reserved + estimate <= max_reserved_bytes)
                    and free >= self.options["reserve_bytes"] + reserved + estimate
                ):
                    try:
                        disk.acquire(shared_token, estimate, kind="image")
                    except BufferError:
                        self._save(state)
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Insufficient shared disk space for NAS image") from None
                        continue
                    state["reservations"][token] = {
                        "bytes": estimate,
                        "pid": os.getpid(),
                        "owner": _owner(os.getpid()),
                    }
                    self._save(state)
                    break
                self._save(state)
            if time.monotonic() >= deadline:
                raise TimeoutError("Insufficient local space for NAS image")
            time.sleep(0.2)
        try:
            yield
        finally:
            disk.release(shared_token)
            with file_lock(self.state / "journal.lock"):
                state = self._read()
                state["reservations"].pop(token, None)
                self._save(state)

    def _exists(self, image_id):
        import docker

        try:
            self.client.images.get(image_id)
            return True
        except docker.errors.ImageNotFound:
            return False

    def _load(self, store):
        from core.io import now

        load_id = uuid.uuid4().hex
        log = self.state / f"{store.image_id[7:]}.{os.getpid()}.{load_id}.load.log"
        timing = log.with_suffix(".timing.json")
        started = time.perf_counter()
        diagnostic = {
            "image_id": store.image_id, "load_id": load_id,
            "owner_pid": os.getpid(), "started_at": now(),
            "timeout_seconds": self.options["load_seconds"],
            "deep_verification": False,
            "import_authentication": False,
            "compressed_bytes": store.record.get("compressed_bytes"),
            "log": str(log), "stage": "starting_docker",
        }
        proc = timer = None
        timed_out = threading.Event()

        def save_diagnostic():
            # Diagnostics must not replace the original image-loading exception.
            try:
                write_json(timing, diagnostic)
            except Exception:
                logging.getLogger(__name__).warning("Cannot save NAS load diagnostic %s", timing, exc_info=True)

        def kill_on_timeout():
            if proc.poll() is None:
                timed_out.set()
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass

        save_diagnostic()
        try:
            with log.open("wb") as out:
                proc = subprocess.Popen(
                    [
                        self.cfg["environment"]["docker_executable"],
                        "--host",
                        self.cfg["environment"]["docker_host"],
                        "load",
                    ],
                    stdin=subprocess.PIPE,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                )
                timer = threading.Timer(self.options["load_seconds"], kill_on_timeout)
                timer.daemon = True
                timer.start()
                diagnostic.update(docker_pid=proc.pid, stage="streaming_archive")
                save_diagnostic()
                stamp = time.perf_counter()
                try:
                    store.write_archive(proc.stdin)
                    proc.stdin.close()
                finally:
                    diagnostic["archive_seconds"] = time.perf_counter() - stamp
                diagnostic["stage"] = "waiting_docker"
                save_diagnostic()
                stamp = time.perf_counter()
                try:
                    code = proc.wait()
                finally:
                    diagnostic["docker_wait_seconds"] = time.perf_counter() - stamp
                timer.cancel()
                timer.join()
            diagnostic["stage"] = "load_result"
            if code:
                raise RuntimeError(f"docker load failed; see {log}")
            diagnostic["stage"] = "complete"
        except BaseException as exc:
            diagnostic.update(error_type=type(exc).__name__, error=str(exc)[:2000])
            if proc is not None:
                diagnostic["returncode_before_cleanup"] = proc.poll()
                diagnostic["killed_for_cleanup"] = proc.poll() is None
                if diagnostic["killed_for_cleanup"]:
                    proc.kill()
                proc.wait()
            exc.add_note(f"NAS image load log: {log}; diagnostic: {timing}")
            raise
        finally:
            if timer is not None:
                timer.cancel()
                timer.join()
            diagnostic.update(
                finished_at=now(), seconds=time.perf_counter() - started,
                timed_out=timed_out.is_set(),
                returncode=proc.returncode if proc is not None else None,
            )
            save_diagnostic()
            try:
                self.lifecycle_event(
                    "load_failed" if "error_type" in diagnostic else "loaded",
                    store.image_id,
                    **{k: v for k, v in diagnostic.items() if k != "image_id"},
                    diagnostic=str(timing),
                )
            except Exception:
                logging.getLogger(__name__).warning("Cannot append NAS load event for %s", log, exc_info=True)

    @contextmanager
    def lease(self, store):
        image_id = store.image_id
        name = image_id.replace(":", "-")
        try:
            from runtime.docker_storage import storage_lease

            with storage_lease(self.cfg), (self.state / (name + ".lease")).open("a+") as lifetime:
                fcntl.flock(lifetime, fcntl.LOCK_SH)
                with file_lock(self.state / (name + ".load.lock")):
                    present = self._exists(image_id)
                    self.lifecycle_event("lease", image_id, present_before=present)
                    if not present:
                        estimate = max(
                            int(store.record["compressed_bytes"] * self.options["expansion_factor"]),
                            self.options["minimum_load_bytes"],
                        )
                        with self._reservation(estimate):
                            # Persist import intent before load so a crash is recoverable.
                            with file_lock(self.state / "journal.lock"):
                                state = self._read()
                                state["images"][image_id] = {"owned": True}
                                self._save(state)
                            self._load(store)
                    # Pre-existing images are intentionally not enrolled as owned.
                yield image_id
        finally:
            if self.options["cleanup"]:
                self.cleanup(image_id)

    def cleanup(self, only=None):
        import docker

        with file_lock(self.state / "journal.lock"):
            ids = list(self._read()["images"])
        results = {}
        for image_id in ids:
            if only and image_id != only:
                continue
            try:
                with (self.state / (image_id.replace(":", "-") + ".lease")).open("a+") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    if self.client.containers.list(all=True, filters={"ancestor": image_id}):
                        results[image_id] = "in_use"
                        continue
                    try:
                        self.client.images.remove(image_id, force=False)
                    except docker.errors.ImageNotFound:
                        pass
                    with file_lock(self.state / "journal.lock"):
                        state = self._read()
                        state["images"].pop(image_id, None)
                        self._save(state)
                    results[image_id] = "removed"
            except BlockingIOError:
                results[image_id] = "leased"
            except (docker.errors.APIError, RuntimeError, OSError) as exc:
                results[image_id] = f"deferred: {exc}"
        for image_id, result in results.items():
            self.lifecycle_event("cleanup", image_id, result=result)
        return results


def _owner(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError):
        return None
