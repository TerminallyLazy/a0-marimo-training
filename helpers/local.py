import hashlib
import json
import os
import stat
import threading
import time
from pathlib import Path

from helpers.sandbox import SandboxMount, get_manager

PLUGIN = "marimo_training"
_lock = threading.RLock()
_hosts = {}


def prepare_workspace(manager, name, data):
    from plugins._sandboxing.helpers import storage

    data.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Early v3 managers prepare writable bindings themselves. Current v3 leaves
    # custom binding permissions to their owner and assigns each guest its own UID.
    if not hasattr(storage, "grant_worker_input"):
        return
    guest = storage.lease_uid(
        manager.config.uid_registry, manager.config.instances_dir / name
    )
    root = storage.open_directory(data)
    try:
        fd = os.open(".", os.O_RDONLY | os.O_DIRECTORY, dir_fd=root)
        try:
            info = os.fstat(fd)
            if info.st_gid != guest:
                os.fchown(fd, -1, guest)
            mode = stat.S_IMODE(info.st_mode)
            if mode & 0o2070 != 0o2070 or info.st_gid != guest:
                os.fchmod(fd, mode | 0o2070)
        finally:
            os.close(fd)
    finally:
        os.close(root)


def open_local(scope, data):
    manager = get_manager()
    name = "service-marimo-" + hashlib.sha256(scope.encode()).hexdigest()[:16]
    with _lock:
        info = next((i for i in manager.list() if i.name == name), None)
        if info and info.ownership.get("plugin_id") != PLUGIN:
            raise ValueError("Notebook sandbox ownership mismatch")
        if not info or info.status != "running":
            prepare_workspace(manager, name, data)
        if not info:
            manager.create(
                name,
                image="docker.io/library/python:3.12-slim",
                service=True,
                sandbox_type="permanent",
                share_usr=False,
                standalone=False,
                ownership={"plugin_id": PLUGIN, "project_id": scope},
                mounts=[
                    SandboxMount(
                        Path(__file__).resolve().parents[1] / "runtime", "/plugin"
                    ),
                    SandboxMount(data, "/data", False),
                ],
                command=["/usr/local/bin/python", "/plugin/serve.py"],
            )
        elif info.status != "running":
            manager.start(name)
    import httpx

    until = time.monotonic() + 1200
    while time.monotonic() < until:
        try:
            settings = json.loads(
                manager.read_file(name, "var/lib/marimo-training/server.json")
            )
            response = httpx.get(
                settings["url"] + "/api/sessions",
                timeout=2,
                trust_env=False,
                headers={"Authorization": "Bearer " + settings["token"]},
            )
            if response.is_success:
                with _lock:
                    if settings["token"] not in _hosts:
                        script = "import sys; from marimo._cli.pair.client import resolve_host; print(resolve_host(sys.argv[1]).token)"
                        result = manager.exec(
                            name, ["python", "-c", script, settings["url"]], timeout=15
                        )
                        if result.exit_code:
                            raise ValueError("Waiting for the local marimo host record")
                        _hosts[settings["token"]] = result.stdout.strip()
                    return {**settings, "host_token": _hosts[settings["token"]]}
        except (OSError, RuntimeError, ValueError, httpx.RequestError):
            pass
        if not manager.is_running(name):
            raise ValueError(
                "Notebook guest stopped during setup. Inspect its sandbox logs."
            )
        time.sleep(1)
    raise ValueError(
        "Notebook setup is still pending. Verify package access and retry."
    )


def cleanup(remove):
    manager = get_manager()
    for info in manager.list():
        if info.service and info.ownership.get("plugin_id") == PLUGIN:
            if remove:
                manager.delete(info.name)
            elif info.status == "running":
                manager.stop(info.name)
