"""Loaded into the selected kernel's scratchpad by the Pair client."""

import base64
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


def valid(value, pattern):
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError("Invalid file or run identifier")
    return value


def atomic(path, data):
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def hardware():
    info = {
        "host": __import__("socket").gethostname(),
        "python": sys.version.split()[0],
        "available_disk": shutil.disk_usage(".").free,
        "gpu": None,
    }
    if shutil.which("nvidia-smi"):
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,compute_cap",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=12,
        )
        if result.returncode == 0:
            info["gpu"] = result.stdout.strip()
    return info


async def cells(action, p):
    import marimo._code_mode as cm

    async with cm.get_context() as ctx:
        if action in {"widgets", "widget"}:
            found = []
            for name, element in globals()["live_values"].items():
                kind = type(element).__name__
                if (
                    name.startswith("_")
                    or not type(element).__module__.startswith("marimo.")
                    or kind not in {"slider", "switch", "text", "number", "dropdown"}
                ):
                    continue
                if action == "widget" and p.get("name") == name:
                    if str(element._id) != p.get("id"):
                        raise ValueError("Widget changed. Refresh the notebook.")
                    ctx.set_ui_value(element, p["value"])
                    return {"name": name}
                val = element.value
                record = {
                    "name": name,
                    "kind": kind,
                    "id": str(element._id),
                    "value": val if isinstance(val, (str, int, float, bool)) else None,
                }
                if kind in {"slider", "number"}:
                    record.update(
                        min=element.start, max=element.stop, step=element.step or 1
                    )
                if kind == "dropdown":
                    record["options"] = list(element.options)
                found.append(record)
            if action == "widget":
                raise ValueError("Widget is no longer available")
            return found
        if action == "help":
            return __import__("pydoc").render_doc(
                cm, renderer=__import__("pydoc").plaintext
            )[:16000]
        if action in {"cell", "run_cell", "delete_cell"}:
            cid = p.get("cell")
            if cid:
                cell = ctx.cells[cid]
                if hashlib.sha256(cell.code.encode()).hexdigest() != p.get("revision"):
                    raise ValueError(
                        "This cell changed. Refresh the notebook before editing."
                    )
                if action == "delete_cell":
                    ctx.delete_cell(cid)
                    return {"cell": cid}
                if action == "cell":
                    ctx.edit_cell(cid, p["code"])
            else:
                cid = ctx.create_cell(p.get("code", ""))
            ctx.run_cell(cid)
            return {"cell": cid}
        return [
            {
                "id": c.id,
                "name": c.name,
                "code": c.code,
                "revision": hashlib.sha256(c.code.encode()).hexdigest(),
                "status": str(getattr(c.status, "value", c.status)),
                "errors": [str(e)[:1000] for e in c.errors],
                "output": str(c.output.data)[:8000] if c.output is not None else "",
                "mime": c.output.mimetype if c.output else "",
                "console": [str(o.data)[:1000] for o in c.console_outputs[-8:]],
            }
            for c in ctx.cells
        ][:250]


def data_file(root, name):
    name = valid(name, r"[A-Za-z0-9_.-]{1,128}\.jsonl")
    return root / "datasets" / name


def upload(root, p):
    path = data_file(root, p["name"])
    path.parent.mkdir(exist_ok=True)
    part = path.with_suffix("." + valid(p["upload"], r"[a-f0-9-]{32,36}") + ".part")
    offset = int(p["offset"])
    chunk = base64.b64decode(p["chunk"], validate=True)
    if len(chunk) > 262144:
        raise ValueError("Upload chunk is too large")
    with part.open("ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if stream.tell() != offset:
            raise ValueError("Upload offset changed. Restart this upload.")
        stream.write(chunk)
        stream.flush()
        size = stream.tell()
    if p.get("last"):
        try:
            os.link(part, path)
        except FileExistsError:
            raise ValueError("This dataset name already exists. Use another name.")
        finally:
            part.unlink(missing_ok=True)
    return {"bytes": size, "path": str(path)}


def validate_decision(row):
    if not isinstance(row, dict) or row.get("state") is None:
        raise ValueError("A decision row needs state, questions and gold.")

    def mapping(key):
        value = row.get(key)
        value = json.loads(value) if isinstance(value, str) else value
        if not isinstance(value, dict) or not value:
            raise ValueError("Expected a nonempty object for " + key)
        return value

    questions, gold = mapping("questions"), mapping("gold")
    if questions.keys() != gold.keys():
        raise ValueError("Each question needs exactly one matching gold answer.")
    for name, question in questions.items():
        if not isinstance(question, dict) or not question.get("instructions"):
            raise ValueError("Add instructions for question " + name)
        kind, choices, label = (
            question.get("type"),
            question.get("criteria"),
            gold[name],
        )
        if kind == "noul" and type(label) is bool:
            continue
        if (
            kind == "choice"
            and isinstance(choices, dict)
            and len(choices) >= 2
            and isinstance(label, str)
            and label in choices
        ):
            continue
        if (
            kind == "score"
            and isinstance(choices, list)
            and len(choices) >= 2
            and type(label) is int
            and 0 <= label < len(choices)
        ):
            continue
        raise ValueError("Invalid decision type, criteria or gold answer for " + name)


def preview(path, recipe):
    import itertools

    data = []
    with path.open() as stream:
        for line in itertools.islice(stream, 4):
            row = json.loads(line)
            if recipe == "instruction":
                messages = row.get("messages")
                if (
                    not isinstance(messages, list)
                    or not messages
                    or any(
                        not isinstance(m, dict)
                        or not isinstance(m.get("content"), str)
                        or not m.get("role")
                        for m in messages
                    )
                ):
                    raise ValueError("Expected a messages array with role and content.")
            elif recipe == "decision":
                validate_decision(row)
            elif not isinstance(row.get("text"), str):
                raise ValueError("Expected one text string per JSONL row.")
            data.append(json.dumps(row, ensure_ascii=False)[:600])
    if len(data) < 2:
        raise ValueError("At least two examples are required.")
    return {"examples": data[:3], "bytes": path.stat().st_size}


def latest(folder):
    path = folder / "state.json"
    state = json.loads(path.read_text()) if path.exists() else {"status": "queued"}
    if state["status"] in {"preparing", "running", "queued"}:
        pid = state.get("pid")
        if pid:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                state.update(
                    status="interrupted", detail="Training worker is no longer running."
                )
    return state


def page_offset(params):
    cursor = params.get("cursor", 0)
    if type(cursor) is not int or not 0 <= cursor <= 2**63 - 1:
        raise ValueError("Use the nonnegative cursor returned by the previous page.")
    return cursor


def history(folder, params):
    import codecs

    source = params.get("stream", "events")
    filenames = {"events": "events.jsonl", "log": "worker.log"}
    if source not in filenames:
        raise ValueError("Choose the events or log stream.")
    cursor = page_offset(params)
    path = folder / filenames[source]
    text = ""
    more = False
    if path.exists():
        with path.open("rb") as stream:
            if cursor > os.fstat(stream.fileno()).st_size:
                raise ValueError(
                    "This stream is shorter than the cursor. Restart at zero."
                )
            stream.seek(cursor)
            data = stream.read(16384)
            more = bool(stream.read(1))
        # Keep ordinary records together. Long lines can span pages.
        boundary = data.rfind(b"\n")
        if more and boundary >= 0:
            data = data[: boundary + 1]
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        text = decoder.decode(data, final=False)
        pending, _ = decoder.getstate()
        if (
            pending
            and not more
            and latest(folder)["status"]
            in {"completed", "failed", "stopped", "interrupted"}
        ):
            text += decoder.decode(b"", final=True)
            pending = b""
        cursor += len(data) - len(pending)
    elif cursor:
        raise ValueError("This stream is missing. Restart at zero.")
    return {"stream": source, "text": text, "cursor": cursor, "has_more": more}


def observe(folder, cursor):
    cursor = max(0, int(cursor))
    events = []
    path = folder / "events.jsonl"
    if path.exists():
        with path.open("rb") as stream:
            stream.seek(cursor)
            for _ in range(256):
                line = stream.readline(65536)
                if not line.endswith(b"\n"):
                    break
                events.append(json.loads(line))
                cursor = stream.tell()
    log = ""
    if (folder / "worker.log").exists():
        with (folder / "worker.log").open("rb") as stream:
            stream.seek(max(0, os.fstat(stream.fileno()).st_size - 4000))
            log = stream.read().decode(errors="replace")
    artifacts = []
    for m in sorted(folder.glob("*.manifest.json")):
        records = json.loads(m.read_text())
        artifacts.append(
            {
                "name": m.name.removesuffix(".manifest.json"),
                "bytes": sum(r["bytes"] for r in records),
                "files": len(records),
            }
        )
    result = {
        "state": latest(folder),
        "events": events,
        "cursor": cursor,
        "artifacts": artifacts,
        "log": log,
    }
    for key in ("environment", "comparison", "decision_metrics", "prediction"):
        if (folder / (key + ".json")).exists():
            result[key] = json.loads((folder / (key + ".json")).read_text())
    return result


def verify_artifact(folder, name, manifest):
    root = folder / name
    entries = json.loads(manifest)
    if (
        not isinstance(entries, list)
        or not entries
        or root.is_symlink()
        or not root.is_dir()
    ):
        raise ValueError(f"Invalid {name} artifact.")
    expected = {entry["path"]: entry for entry in entries}
    seen = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Unexpected link in {name}.")
        if path.is_dir():
            continue
        relative = path.relative_to(root).as_posix()
        entry = expected.get(relative)
        if not entry or not path.is_file() or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"{name} files do not match the manifest.")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"{name} integrity check failed.")
        seen.add(relative)
    if len(seen) != len(entries):
        raise ValueError(f"{name} files do not match the manifest.")


def launch(folder, action, p):
    with (folder / ".launch").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        spec_path = folder / "spec.json"
        if action == "start":
            if spec_path.exists():
                if json.loads(spec_path.read_text()) != p["spec"]:
                    raise ValueError("This run ID belongs to another recipe.")
                return latest(folder)
            if not hardware()["gpu"]:
                raise ValueError(
                    "No NVIDIA GPU detected. Attach a GPU in molab or select a CUDA notebook."
                )
            preview(Path(p["spec"]["dataset"]), p["spec"]["recipe"])
            atomic(spec_path, p["spec"])
        elif not spec_path.is_file():
            raise ValueError("Run not found.")
        elif latest(folder)["status"] in {"running", "preparing", "queued"}:
            raise ValueError("This run already has an active worker.")
        checkpoint = ""
        if action == "resume":
            checkpoint = valid(p.get("checkpoint"), r"checkpoint-[0-9]+")
            verify_artifact(
                folder,
                checkpoint,
                (folder / (checkpoint + ".manifest.json")).read_bytes(),
            )
        if action in {"merged", "gguf", "compare", "predict"}:
            manifest = folder / "adapter.manifest.json"
            if not manifest.is_file():
                raise ValueError("This run has no completed adapter.")
            verify_artifact(folder, "adapter", manifest.read_bytes())
        if action == "predict":
            if (
                not isinstance(p.get("questions"), dict)
                or not p["questions"]
                or not p.get("state")
            ):
                raise ValueError("Enter a state and a JSON question object.")
            atomic(
                folder / "request.json",
                {"state": p["state"], "questions": p["questions"]},
            )
            (folder / "prediction.json").unlink(missing_ok=True)
        if action == "compare":
            (folder / "prompt.txt").write_text(p["prompt"][:8000])
        (folder / "stop").unlink(missing_ok=True)
        (folder / "trainer.py").write_text(p["trainer"])
        atomic(folder / "state.json", {"status": "queued", "time": time.time()})
        with (folder / "worker.log").open("a") as log:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(folder / "trainer.py"),
                    str(folder),
                    "train" if action == "start" else action,
                    checkpoint,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        return {"status": "queued", "pid": proc.pid}


def decision_operation(folder, action, p):
    import socket
    import tempfile

    manifest = folder / "adapter.manifest.json"
    if (
        not manifest.exists()
        or json.loads((folder / "spec.json").read_text())["recipe"] != "decision"
    ):
        raise ValueError("The exported decision adapter is unavailable.")
    if latest(folder).get("status") in {"queued", "running", "preparing"}:
        raise ValueError("Wait for this run to finish before using its adapter.")
    manifest_bytes = manifest.read_bytes()
    version = hashlib.sha256(manifest_bytes).hexdigest()
    if action in {"decision_questions", "decision_version"}:
        stored = folder / "decision_questions.json"
        if stored.is_file():
            schemas = json.loads(stored.read_text())
        else:
            spec = json.loads((folder / "spec.json").read_text())
            schemas = []
            with Path(spec["dataset"]).open() as source:
                for line in source:
                    if not line.strip():
                        continue
                    q = json.loads(line)["questions"]
                    if isinstance(q, str):
                        q = json.loads(q)
                    if q not in schemas:
                        schemas.append(q)
                    if len(schemas) >= 128:
                        break
            atomic(stored, schemas)
        return {"digest": version, "schemas": schemas}
    if version != p["digest"]:
        raise ValueError(
            "This adapter changed. Select its new version under Artifacts."
        )
    socket_id = hashlib.sha256(
        ("verified-adapter:" + str(folder) + version + str(os.getuid())).encode()
    ).hexdigest()[:24]
    home = Path(tempfile.gettempdir()) / ("a0-decision-" + socket_id)
    home.mkdir(exist_ok=True, mode=0o700)
    if (
        home.is_symlink()
        or home.stat().st_uid != os.getuid()
        or home.stat().st_mode & 0o077
    ):
        raise ValueError("The decision worker needs a private socket directory.")
    address = home / "model.sock"
    if action == "decision_prepare":
        with (home / "worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return {"ready": address.is_socket()}
            error = address.with_suffix(".error")
            if error.exists() and time.time() - error.stat().st_mtime < 30:
                raise ValueError(error.read_text())
            error.unlink(missing_ok=True)
            address.unlink(missing_ok=True)
            verify_artifact(folder, "adapter", manifest_bytes)
            script = home / "server.py"
            script.write_text(p["server"])
            python = folder.parents[1] / "trainer-env/bin/python"
            with (home / "model.log").open("w") as log:
                subprocess.Popen(
                    [str(python), str(script), str(folder), str(address)],
                    stdout=log,
                    stderr=log,
                    stdin=subprocess.DEVNULL,
                    pass_fds=(lock.fileno(),),
                    start_new_session=True,
                )
            return {"ready": False}
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(75)
        client.connect(str(address))
        client.sendall(
            json.dumps({"state": p["state"], "questions": p["questions"]}).encode()
            + b"\n"
        )
        with client.makefile("rb") as stream:
            return json.loads(stream.readline(2000000))


async def operation(action, p, scope):
    if action in {
        "widgets",
        "widget",
        "cells",
        "cell",
        "run_cell",
        "delete_cell",
        "help",
    }:
        return await cells(action, p)
    if action == "saved_source":
        import asyncio
        import marimo._code_mode as cm
        from marimo._ast.parse import parse_notebook

        path = Path(p["filename"])
        for _ in range(12):
            async with cm.get_context() as ctx:
                expected = [c.code.strip() for c in ctx.cells]
            if path.is_file():
                source = path.read_text()
                parsed = parse_notebook(source)
                if parsed and [c.code.strip() for c in parsed.cells] == expected:
                    return {
                        "saved": True,
                        "sha256": hashlib.sha256(source.encode()).hexdigest(),
                    }
            await asyncio.sleep(0.25)
        raise ValueError(
            "The notebook editor has not persisted these cells yet. Open its editor and save, then retry."
        )
    if action == "probe":
        return hardware()
    root = (Path.cwd() / ".a0-training" / scope).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if action in {"model_library", "model_download"}:
        library = root / "models"
        library.mkdir(exist_ok=True)
        if action == "model_library":
            entries = []
            for record in library.glob("*/download.json"):
                entry = json.loads(record.read_text())
                if entry["status"] in {"queued", "resolving", "downloading"}:
                    try:
                        os.kill(entry["pid"], 0)
                    except ProcessLookupError:
                        entry.update(
                            status="failed",
                            detail="Download interrupted. Retry to continue.",
                        )
                entries.append(entry)
            roots = [
                (
                    Path(
                        os.environ.get("HF_HUB_CACHE")
                        or Path(
                            os.environ.get(
                                "HF_HOME", Path.home() / ".cache/huggingface"
                            )
                        )
                        / "hub"
                    ),
                    "models--*/snapshots/*",
                    "Hugging Face cache",
                ),
                (
                    Path(
                        os.environ.get("LMSTUDIO_MODELS_DIRECTORY")
                        or Path.home() / ".lmstudio/models"
                    ),
                    "*/*",
                    "LM Studio",
                ),
                (root / "runs", "*/merged", "Merged model"),
                (root / "runs", "*/model", "Trained model"),
            ]
            available = []
            for base, pattern, label in roots:
                for path in base.glob(pattern):
                    if len(available) >= 150:
                        break
                    if not (path / "config.json").is_file() or not any(
                        path.glob("model*.safetensors")
                    ):
                        continue
                    name = (
                        path.parents[1].name.removeprefix("models--").replace("--", "/")
                        if label == "Hugging Face cache"
                        else path.parent.name + "/" + path.name
                    )
                    available.append({"id": name, "source": label, "path": str(path)})
            return {"models": entries, "available": available}
        repo = valid(
            p.get("repo"),
            r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}",
        )
        folder = library / hashlib.sha256(repo.encode()).hexdigest()[:24]
        folder.mkdir(exist_ok=True)
        with (folder / "launch.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            record = folder / "download.json"
            if record.exists():
                entry = json.loads(record.read_text())
                if entry["status"] == "ready" and Path(entry["path"]).is_dir():
                    return entry
                if entry["status"] in {"queued", "resolving", "downloading"}:
                    try:
                        os.kill(entry["pid"], 0)
                        return entry
                    except ProcessLookupError:
                        pass
            worker = folder / "fetch.py"
            worker.write_text(p["worker"])
            with (folder / "log").open("w") as log:
                proc = subprocess.Popen(
                    [sys.executable, str(worker), str(folder), repo],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                    start_new_session=True,
                )
            initial = {"repo": repo, "status": "queued", "pid": proc.pid}
            atomic(record, initial)
            return initial
    if action == "upload":
        return upload(root, p)
    if action == "browse":
        base = Path(p.get("directory") or ".").expanduser().resolve()
        entries = []
        for path in sorted(
            base.iterdir(), key=lambda f: (not f.is_dir(), f.name.casefold())
        ):
            if path.name.startswith(".") or path.is_symlink():
                continue
            if path.is_dir() or path.suffix == ".jsonl":
                entries.append(
                    {"name": path.name, "path": str(path), "directory": path.is_dir()}
                )
            if len(entries) >= 250:
                break
        return {"path": str(base), "parent": str(base.parent), "entries": entries}
    if action == "preview":
        return preview(Path(p["dataset"]).expanduser(), p["recipe"])
    folder = root / "runs" / valid(p["run"], r"[a-f0-9]{32}")
    if action in {
        "decision_prepare",
        "decision_score",
        "decision_version",
        "decision_questions",
    }:
        return decision_operation(folder, action, p)
    if action in {"start", "register"}:
        folder.mkdir(exist_ok=True, parents=True)
    if action == "register":
        if not (folder / "spec.json").exists():
            atomic(folder / "spec.json", p["spec"])
            atomic(folder / "state.json", {"status": "ready", "time": time.time()})
        (folder / "recorder.py").write_text(p["recorder"])
        return {"directory": str(folder)}
    if action in {"start", "resume", "gguf", "merged", "compare", "predict"}:
        return launch(folder, action, p)
    if action in {"observe", "history"}:
        if not (folder / "spec.json").is_file():
            raise ValueError("Run directory is missing on this runtime.")
        if action == "history":
            return history(folder, p)
        return observe(folder, p.get("cursor", 0))
    if action == "stop":
        (folder / "stop").touch()
        return {"status": "stop requested"}
    name = valid(
        p["artifact"], r"(?:model|adapter|merged|gguf|checkpoint-[0-9]+|report)"
    )
    file = folder / (name + ".manifest.json")
    if action == "artifact_manifest" and not file.is_file():
        raise ValueError("This artifact has no completed manifest on the runtime.")
    raw = file.read_bytes()
    manifest = json.loads(raw)
    if action == "artifact_manifest":
        cursor = page_offset(p)
        version = hashlib.sha256(raw).hexdigest()
        if cursor > len(manifest) or (
            p.get("digest") is not None and p["digest"] != version
        ):
            raise ValueError("The artifact listing changed. Restart at zero.")
        page = manifest[cursor : cursor + 64]
        end = cursor + len(page)
        return {
            "artifact": name,
            "files": page,
            "digest": version,
            "cursor": end,
            "has_more": end < len(manifest),
        }
    if action == "manifest":
        return manifest
    if action == "chunk":
        match = next(e for e in manifest if e["path"] == p["file"])
        artifact_root = (folder / name).resolve()
        file = (artifact_root / match["path"]).resolve()
        if not file.is_relative_to(artifact_root):
            raise ValueError("Invalid artifact path")
        with file.open("rb") as src:
            src.seek(int(p["offset"]))
            return base64.b64encode(src.read(262144)).decode()
    raise ValueError("Unknown notebook action")
