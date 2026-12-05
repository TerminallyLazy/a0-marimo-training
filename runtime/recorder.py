"""Small adapter for a trainer written directly in a marimo cell."""

import contextlib
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path


class NotebookRun:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.spec = json.loads((self.directory / "spec.json").read_text())

    def state(self, status, detail=""):
        path = self.directory / "state.json"
        tmp = path.with_suffix(".new")
        tmp.write_text(
            json.dumps(
                {
                    "status": status,
                    "detail": detail,
                    "pid": os.getpid(),
                    "time": time.time(),
                }
            )
        )
        tmp.replace(path)

    @contextlib.contextmanager
    def training(self):
        with (self.directory / ".worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.state("running")
            try:
                yield self
            except BaseException as exc:
                self.state("failed", str(exc)[:1000])
                raise
            else:
                self.state("stopped" if self.stop_requested else "completed")

    @property
    def stop_requested(self):
        return (self.directory / "stop").exists()

    def log(self, step, **metrics):
        row = {
            "kind": "metrics",
            "step": int(step),
            "total": self.spec["steps"],
            "time": time.time(),
        }
        for key, value in metrics.items():
            if (
                key not in row
                and isinstance(value, (float, int))
                and math.isfinite(value)
            ):
                row[key] = value
        with (self.directory / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    def artifact(self, name):
        import re

        if not re.fullmatch(r"(?:adapter|model|checkpoint-[0-9]+)", name):
            raise ValueError(
                "Use model, adapter or checkpoint-<step> as the artifact directory."
            )
        root = self.directory / name
        rows = []
        for path in sorted(root.rglob("*")):
            if path.is_file() and not path.is_symlink():
                with path.open("rb") as stream:
                    rows.append(
                        {
                            "path": path.relative_to(root).as_posix(),
                            "bytes": path.stat().st_size,
                            "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                        }
                    )
        if not rows:
            raise ValueError("No artifact files were saved.")
        target = self.directory / (name + ".manifest.json")
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows))
        tmp.replace(target)
