import base64
import hashlib
import json
import math
import re
import shutil
import sqlite3
import fcntl
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import quote, urlsplit

import httpx

from helpers import files, plugins, projects, secrets
from usr.plugins.marimo_training.helpers.local import open_local
from usr.plugins.marimo_training.helpers.pair import Pair, clean_url

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = "marimo_training"
READ = {"summary", "observe", "history", "artifact_manifest"}
NOTEBOOK = {
    "widgets",
    "widget",
    "browse",
    "cells",
    "cell",
    "run_cell",
    "delete_cell",
    "execute",
    "help",
    "probe",
    "save",
    "preview",
}
TRAIN = {
    "decision_questions",
    "model_download",
    "model_library",
    "predict",
    "register",
    "start",
    "stop",
    "resume",
    "compare",
    "merged",
    "gguf",
    "collect",
    "preview",
    "probe",
    "wasm",
}
_token_lock = threading.Lock()


def save_secret(manager, name, value):
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9_./+=:~-]{1,8192}", value
    ):
        raise ValueError("Enter the raw API token.")
    with _token_lock, manager._lock:
        lines = [
            line
            for line in manager.get_masked_secrets().splitlines()
            if not line.startswith(name + "=")
        ]
        manager.save_secrets_with_merge("\n".join([*lines, name + "=" + value]))


def recipe(p):
    s = {
        "model": str(p.get("model", "")).strip(),
        "dataset": str(p.get("dataset", "")).strip(),
        "recipe": p.get("recipe", "instruction"),
        "revision": str(p.get("revision", "")).strip(),
        "precision": p.get("precision", "auto"),
    }
    if (
        not s["model"]
        or not s["dataset"]
        or s["recipe"] not in {"instruction", "pretraining", "decision", "scratch"}
        or s["precision"] not in {"auto", "fp16", "bf16"}
    ):
        raise ValueError("Choose a model, dataset, recipe and precision.")
    for key, default, low, high in [
        ("rank", 16, 1, 512),
        ("alpha", 32, 1, 2048),
        ("sequence", 2048, 32, 262144),
        ("batch", 1, 1, 1024),
        ("accumulation", 4, 1, 4096),
        ("steps", 100, 1, 10000000),
        ("save_steps", 25, 1, 10000000),
        ("seed", 3407, 0, 2147483647),
        ("learning_rate", 0.0002, 1e-9, 1.0),
        ("eval_fraction", 0.1, 0.001, 0.9),
    ]:
        s[key] = type(default)(p.get(key, default))
        if not math.isfinite(s[key]) or not low <= s[key] <= high:
            raise ValueError("Out of range: " + key)
    for key in ("qlora", "gradient_checkpointing"):
        s[key] = p.get(key, True)
        if not isinstance(s[key], bool):
            raise ValueError("Expected a switch value for " + key)
    s["modules"] = p.get(
        "modules",
        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    if (
        not isinstance(s["modules"], list)
        or not s["modules"]
        or not all(isinstance(v, str) and re.fullmatch(r"\w+", v) for v in s["modules"])
    ):
        raise ValueError("Provide a list of target module names.")
    return s


class Workspace:
    def __init__(self, context, agent=None):
        if context is None:
            raise ValueError("Select a chat to open Model Training.")
        if PLUGIN not in plugins.get_enabled_plugins(agent or context.agent0):
            raise ValueError("Enable Model Training in this context.")
        self.agent = agent or context.agent0
        # Native subordinate and parallel tool contexts can have their own chat ID.
        from agent import AgentContext

        visited = {context.id}
        while not projects.get_context_project_name(context):
            parent_id = context.get_data("_parallel_parent_context_id")
            if context.get_output_data("parent_context_kind") == "subordinate":
                parent_id = context.get_output_data("parent_context_id")
            if not parent_id or parent_id in visited:
                break
            parent = AgentContext.get(parent_id)
            if parent is None:
                break
            visited.add(parent_id)
            context = parent
        project = projects.get_context_project_name(context)
        self.scope = ("project:" + project) if project else ("chat:" + context.id)
        self.key = hashlib.sha256(self.scope.encode()).hexdigest()[:24]
        self.context, self.project = context, project
        self.home = Path(files.get_abs_path("usr/plugin_data", PLUGIN, self.key))
        self.home.mkdir(parents=True, exist_ok=True)
        base = Path(projects.get_project_folder(project)) if project else self.home
        self.data = base / "model-training"
        self.db = sqlite3.connect(self.home / "control.sqlite", timeout=20)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS decision_job(slot INTEGER PRIMARY KEY CHECK(slot=1), contract TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS decision_purpose(slot INTEGER PRIMARY KEY CHECK(slot=1),description TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS decision_endpoint(slot INTEGER PRIMARY KEY CHECK(slot=1),base TEXT NOT NULL,model TEXT NOT NULL,secret TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS decision_binding(slot INTEGER PRIMARY KEY CHECK(slot=1),run TEXT NOT NULL,digest TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS notebooks(id TEXT PRIMARY KEY, name TEXT, url TEXT, remote TEXT, secret TEXT, agent INTEGER DEFAULT 1);
            CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, notebook TEXT, spec TEXT, created REAL, state TEXT DEFAULT '{}', cursor INTEGER DEFAULT 0);
            CREATE TABLE IF NOT EXISTS events(run TEXT, cursor INTEGER, data TEXT, PRIMARY KEY(run,cursor));
        """)

    def kernel(self, book):
        if book["url"] == "local":
            settings = open_local(self.scope, self.data / "workspace")
            pair = Pair(**settings)
            if not any(b.get("notebook_id") == book["remote"] for b in pair.sessions()):
                records = pair.catalog()["notebooks"]
                matches = [
                    b
                    for b in records
                    if Path(b.get("path", "")).name == Path(book["name"]).name
                ]
                if len(matches) != 1:
                    pair.close()
                    raise ValueError(
                        "The saved notebook is missing. Reconnect to its file."
                    )
                remote = matches[0]["id"]
                pair.runtime(remote)
                with self.db:
                    self.db.execute(
                        "UPDATE notebooks SET remote=? WHERE id=?", (remote, book["id"])
                    )
                book["remote"] = remote
            return pair
        token = (
            secrets.get_secrets_manager(self.context)
            .load_secrets()
            .get(book["secret"], "")
        )
        return Pair(book["url"], token)

    def call(self, pair, book, action, p):
        source = (ROOT / "runtime/notebook.py").read_text()
        code = (
            "import json as _a0_json\n_a0_ns = {'live_values': dict(globals(), **locals())}\nexec("
            + repr(source)
            + ", _a0_ns)\n"
            "print('A0_RESULT=' + _a0_json.dumps(await _a0_ns['operation']("
            + repr(action)
            + ", "
            + repr(p)
            + ", "
            + repr(self.key)
            + ")))"
        )
        return pair.value(book["remote"], code)

    def connect(self, p):
        url = clean_url(p["url"]) if p.get("url") else "local"
        settings = (
            open_local(self.scope, self.data / "workspace")
            if url == "local"
            else {"url": url, "token": str(p.get("token", ""))}
        )
        pair = Pair(**settings)
        try:
            if url == "local":
                catalog = pair.catalog()
                if p.get("create"):
                    name = str(p["create"]).strip()
                    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _.-]{0,65}", name):
                        raise ValueError(
                            "Use letters, numbers, spaces, dashes and dots in the notebook name."
                        )
                    record = pair.mutate(
                        "POST",
                        "notebooks",
                        {
                            "project_id": catalog["projects"][0]["id"],
                            "path": name.removesuffix(".py") + ".py",
                        },
                    )
                    remote = record["id"]
                else:
                    remote = p.get("remote")
                    if not remote:
                        return {
                            "choices": [
                                {"id": r["id"], "name": r.get("name") or r["id"]}
                                for r in catalog["notebooks"]
                            ]
                        }
                pair.runtime(remote)
            sessions = pair.sessions()
            remote = remote if url == "local" else p.get("remote")
            if not remote and p.get("session"):
                remote = next(
                    (
                        s["notebook_id"]
                        for s in sessions
                        if s["session_id"] == p["session"]
                    ),
                    None,
                )
                if not remote:
                    raise ValueError(
                        "The session in the Pair prompt has expired. Copy a fresh prompt."
                    )
            if not remote and len(sessions) == 1:
                remote = sessions[0]["notebook_id"]
            found = next((s for s in sessions if s.get("notebook_id") == remote), None)
            if not found:
                if remote:
                    raise ValueError("Selected notebook has no active Pair session.")
                return {
                    "choices": [
                        {
                            "id": s["notebook_id"],
                            "name": s.get("filename") or s["notebook_id"],
                        }
                        for s in sessions
                    ]
                }
            name = found.get("filename") or remote
            identity = name if url == "local" else remote
            key = uuid.uuid5(
                uuid.NAMESPACE_URL, self.key + "|" + url + "|" + identity
            ).hex
            if p.get("replace"):
                saved = self.db.execute(
                    "SELECT url FROM notebooks WHERE id=?", (p["replace"],)
                ).fetchone()
                if not saved or saved["url"] == "local" or url == "local":
                    raise ValueError("Select a saved remote notebook to reconnect.")
                key = p["replace"]
            enabled = p.get("allow_agents", True)
            if not isinstance(enabled, bool):
                raise ValueError("Invalid agent access setting.")
            secret = "MARIMO_PAIR_" + key.upper()
            name = found.get("filename") or remote
            self.call(pair, {"remote": remote}, "help", {})
            if url != "local" and settings["token"]:
                token = settings["token"]
                sm = (
                    secrets.get_project_secrets_manager(self.project)
                    if self.project
                    else secrets.get_default_secrets_manager()
                )
                save_secret(sm, secret, token)
            with self.db:
                self.db.execute(
                    "INSERT INTO notebooks(id,name,url,remote,secret,agent) VALUES(?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET name=excluded.name,url=excluded.url,remote=excluded.remote",
                    (key, name, url, remote, secret, int(enabled)),
                )
            return {"notebook": key, "name": name}
        finally:
            pair.close()

    def summary(self):
        books = [
            dict(r)
            for r in self.db.execute(
                "SELECT id,name,agent,url FROM notebooks ORDER BY rowid DESC"
            )
        ]
        for b in books:
            b["runtime"] = (
                "Local"
                if b["url"] == "local"
                else (
                    "molab"
                    if (urlsplit(b["url"]).hostname or "").endswith(
                        (".molab.run", ".marimo.io")
                    )
                    else "Remote"
                )
            )
            del b["url"]
        runs = [
            dict(r)
            for r in self.db.execute(
                "SELECT * FROM runs ORDER BY created DESC LIMIT 200"
            )
        ]
        for r in runs:
            r["spec"], r["state"] = json.loads(r["spec"]), json.loads(r["state"])
        from usr.plugins.marimo_training.helpers.decision import selected

        return {"notebooks": books, "runs": runs, "decision": selected(self)}

    def operate(self, action, p, role="user"):
        try:
            return self._operate(action, p, role)
        except httpx.RequestError:
            raise ValueError(
                "Could not reach the runtime or inference endpoint. Check the connection and try again."
            ) from None

    def _operate(self, action, p, role):
        if role == "user" and isinstance(action, str) and action.startswith("dataset_"):
            from usr.plugins.marimo_training.helpers.datasets import operate

            return operate(self, action, p)
        if role == "user" and action == "decision_endpoint":
            from usr.plugins.marimo_training.helpers.decision import use_endpoint

            return use_endpoint(self, p)
        if role == "user" and action == "decision_use":
            from usr.plugins.marimo_training.helpers.decision import activate

            return activate(self, p)
        if role == "user" and action == "decision_clear":
            with self.db:
                self.db.execute("DELETE FROM decision_job")
                self.db.execute("DELETE FROM decision_binding")
                self.db.execute("DELETE FROM decision_endpoint")
            return {"cleared": True}
        if role in {"user", "decision"} and action == "decision_score":
            from usr.plugins.marimo_training.helpers.decision import decide

            return decide(
                self, p.get("state"), p.get("questions"), p.get("job"),
                require_model=role == "decision" and p.get("require_model") is True,
            )
        if action == "model_search" and role in {"user", "train"}:
            from usr.plugins.marimo_training.helpers.catalog import search

            return search(self.agent, p)
        if action == "summary":
            return self.summary()
        if action in {"endpoint_test", "endpoint_use"} and role == "user":
            from usr.plugins.marimo_training.helpers.inference import (
                credential,
                models_at,
            )

            base = str(p["base"]).strip().rstrip("/")
            key = str(p.get("key", ""))
            available = models_at(base, key)
            if action == "endpoint_use":
                if p.get("model") not in available:
                    raise ValueError("Select a loaded model returned by this endpoint.")
                from usr.plugins.marimo_training.helpers.inference import post_inference

                probe = post_inference(
                    base,
                    key,
                    "chat/completions",
                    {
                        "model": p["model"],
                        "messages": [{"role": "user", "content": "Reply OK"}],
                        "max_tokens": 8,
                        "stream": False,
                    },
                )
                if not probe.get("choices") or "message" not in probe["choices"][0]:
                    raise ValueError("This server did not return a chat completion.")
                if key:
                    save_secret(
                        secrets.get_default_secrets_manager(), credential(base), key
                    )
                return {
                    "provider": "marimo_unsloth",
                    "name": p["model"],
                    "api_base": base,
                }
            return {"models": available}
        if action == "connect" and role == "user":
            return self.connect(p)
        row = self.db.execute(
            "SELECT * FROM runs WHERE id=?", (str(p.get("run", "")),)
        ).fetchone()
        book = self.db.execute(
            "SELECT * FROM notebooks WHERE id=?",
            (row["notebook"] if row else str(p.get("notebook", "")),),
        ).fetchone()
        if row and p.get("notebook") and row["notebook"] != p["notebook"]:
            raise ValueError("That run belongs to a different notebook.")
        if book:
            book = dict(book)
        if not book:
            raise ValueError("Connect and select a notebook first.")
        if (
            role != "user"
            and action not in READ
            and (
                not book["agent"]
                or action
                not in (
                    NOTEBOOK if role == "pair" else TRAIN if role == "train" else set()
                )
            )
        ):
            raise ValueError("This agent lacks permission for that notebook operation.")
        if action == "decision_questions" and role in {"user", "train"} and row:
            from contextlib import closing

            with closing(self.kernel(book)) as pair:
                return self.call(pair, book, action, {"run": row["id"]})
        if action == "editor" and role == "user":
            from usr.plugins.marimo_training.helpers.editor import launch

            return launch(self, book)
        if action == "grant" and role == "user":
            with self.db:
                self.db.execute(
                    "UPDATE notebooks SET agent=? WHERE id=?",
                    (int(p.get("enable") is True), book["id"]),
                )
            return {"enabled": p.get("enable") is True}
        if action not in NOTEBOOK | TRAIN | READ | {"upload"}:
            raise ValueError("Unknown operation")
        if (
            action
            in {
                "predict",
                "observe",
                "history",
                "artifact_manifest",
                "decision_questions",
                "stop",
                "resume",
                "collect",
                "gguf",
                "merged",
                "compare",
                "wasm",
            }
            and row is None
        ):
            raise ValueError("Run not found in the selected project.")
        if action == "observe":
            return self.observe(book, row, p)
        if action == "wasm":
            from usr.plugins.marimo_training.helpers.report import make_report

            return make_report(self, row, bool(p.get("offline")))
        pair = self.kernel(book)
        try:
            if action == "model_download":
                return self.call(
                    pair,
                    book,
                    action,
                    {
                        "repo": p.get("repo"),
                        "worker": (ROOT / "runtime/hub_download.py").read_text(),
                    },
                )
            if action == "execute":
                return pair.execute(book["remote"], str(p["code"]))
            if action == "save" and book["url"] != "local":
                current = next(
                    (s for s in pair.sessions() if s["notebook_id"] == book["remote"]),
                    {},
                )
                if (
                    not current.get("session_id")
                    or current.get("id_header") == "Marimo-Session-Id"
                    or current["notebook_id"] == current.get("filename")
                    or current["notebook_id"] == current.get("path")
                ):
                    return self.call(
                        pair,
                        book,
                        "saved_source",
                        {
                            "filename": current.get("filename")
                            or current.get("path")
                            or book["name"]
                        },
                    )
            if action == "save":
                return pair.mutate(
                    "POST", "notebooks/" + quote(book["remote"], safe="") + "/save", {}
                )
            if action == "register":
                run = str(p.get("run") or uuid.uuid4().hex)
                if not re.fullmatch("[a-f0-9]{32}", run):
                    raise ValueError("Invalid run ID")
                spec = {
                    "recipe": "notebook",
                    "model": str(p.get("model") or "Notebook training")[:180],
                    "steps": int(p["steps"]),
                }
                if not 1 <= spec["steps"] <= 10000000:
                    raise ValueError("Specify a positive optimizer step count.")
                if row and json.loads(row["spec"]) != spec:
                    raise ValueError("Run ID is already in use.")
                result = self.call(
                    pair,
                    book,
                    "register",
                    {
                        "run": run,
                        "spec": spec,
                        "recorder": (ROOT / "runtime/recorder.py").read_text(),
                    },
                )
                with self.db:
                    self.db.execute(
                        "INSERT OR IGNORE INTO runs(id,notebook,spec,created) VALUES(?,?,?,?)",
                        (run, book["id"], json.dumps(spec), time.time()),
                    )
                directory = result["directory"]
                return {
                    "run": run,
                    "directory": directory,
                    "code": "from runpy import run_path\nfrom pathlib import Path\nrun_dir = Path("
                    + repr(directory)
                    + ")\nrun = run_path(str(run_dir / 'recorder.py'))['NotebookRun'](run_dir)",
                }
            if (
                row
                and json.loads(row["spec"]).get("recipe") == "notebook"
                and action in {"resume", "gguf", "merged", "compare"}
            ):
                raise ValueError(
                    "Use the notebook trainer to resume, export or evaluate this custom run."
                )
            if row:
                recipe_name = json.loads(row["spec"]).get("recipe")
                if recipe_name == "scratch" and action in {"merged", "compare", "gguf"}:
                    raise ValueError(
                        "Use the exported full model for this from-scratch run."
                    )
                decision = recipe_name == "decision"
                if decision and action in {"compare", "gguf", "merged"}:
                    raise ValueError("Use Predict with the exported decision adapter.")
                if action == "predict" and not decision:
                    raise ValueError("Select a trained decision model.")
            if action == "start":
                run = str(p.get("run") or uuid.uuid4().hex)
                if not re.fullmatch("[a-f0-9]{32}", run):
                    raise ValueError("Invalid run ID")
                spec = recipe(p["spec"])
                if row and json.loads(row["spec"]) != spec:
                    raise ValueError("This run ID already belongs to another recipe.")
                if not row:
                    if not self.call(pair, book, "probe", {})["gpu"]:
                        raise ValueError(
                            "Attach a CUDA GPU in the notebook runtime before training."
                        )
                    self.call(pair, book, "preview", spec)
                with self.db:
                    self.db.execute(
                        "INSERT OR IGNORE INTO runs(id,notebook,spec,created) VALUES(?,?,?,?)",
                        (run, book["id"], json.dumps(spec), time.time()),
                    )
                p = {"run": run, "spec": spec}
            if action in {"predict", "start", "resume", "gguf", "merged", "compare"}:
                p = {**p, "trainer": (ROOT / "runtime/trainer.py").read_text()}
            if action == "collect":
                return self.collect(pair, book, p)
            result = self.call(pair, book, action, p)
            if action in {"cell", "delete_cell"} and book["url"] == "local":
                pair.mutate(
                    "POST", "notebooks/" + quote(book["remote"], safe="") + "/save", {}
                )
            return {**result, "run": p["run"]} if action == "start" else result
        finally:
            pair.close()

    def observe(self, book, row, p):
        cursor = row["cursor"]
        pair = None
        try:
            pair = self.kernel(book)
            view = self.call(
                pair, book, "observe", {"run": row["id"], "cursor": cursor}
            )
            with self.db:
                if view["events"]:
                    self.db.execute(
                        "INSERT OR IGNORE INTO events VALUES(?,?,?)",
                        (row["id"], cursor, json.dumps(view["events"])),
                    )
                self.db.execute(
                    "UPDATE runs SET state=?,cursor=? WHERE id=? AND cursor=?",
                    (json.dumps(view["state"]), view["cursor"], row["id"], cursor),
                )
        except Exception as exc:
            view = {
                "state": {
                    "status": "disconnected",
                    "detail": "Could not reach the notebook. Reconnect its runtime."
                    if isinstance(exc, httpx.RequestError)
                    else str(exc)[:280],
                },
                "artifacts": [],
                "log": "",
                "cursor": cursor,
            }
        finally:
            if pair:
                pair.close()
        batches = self.db.execute(
            "SELECT cursor, data FROM events WHERE run=? ORDER BY cursor DESC LIMIT 256",
            (row["id"],),
        ).fetchall()
        events = [e for batch in reversed(batches) for e in json.loads(batch["data"])]
        view["history_truncated"] = (
            bool(batches and batches[-1]["cursor"]) or len(events) > 4000
        )
        view["events"] = events[-4000:]
        for event in view["events"]:
            if event.get("kind") == "evaluation" and "accuracy" in event:
                event.setdefault("eval_accuracy", event["accuracy"])
        return view

    def collect(self, pair, book, p):
        if not re.fullmatch(
            r"(?:model|adapter|merged|gguf|checkpoint-[0-9]+)",
            str(p.get("artifact", "")),
        ):
            raise ValueError("Choose a known run artifact.")
        records = self.call(pair, book, "manifest", p)
        target = self.data / "artifacts" / p["run"] / p["artifact"]
        target.parent.mkdir(parents=True, exist_ok=True)
        version = hashlib.sha256(
            json.dumps(records, sort_keys=True).encode()
        ).hexdigest()[:16]
        if not records:
            raise ValueError("This artifact has no files.")
        for record in records:
            relative = Path(record["path"])
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or not relative.parts
                or record["bytes"] < 0
                or not re.fullmatch("[0-9a-f]{64}", record["sha256"])
            ):
                raise ValueError("Invalid artifact manifest.")

        def matches(path, record):
            if (
                path.is_symlink()
                or not path.is_file()
                or path.stat().st_size != record["bytes"]
            ):
                return False
            with path.open("rb") as stream:
                return (
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    == record["sha256"]
                )

        with (target.parent / ("." + target.name + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if target.exists() and not all(
                matches(target / r["path"], r) for r in records
            ):
                target = target.with_name(target.name + "-" + version)
            if target.exists() and all(matches(target / r["path"], r) for r in records):
                return {"path": str(target), "files": len(records)}
            stage = target.parent / ("." + p["artifact"] + "-" + version + ".partial")
            stage.mkdir(exist_ok=True, mode=0o700)
            for record in records:
                path = (stage / record["path"]).resolve()
                if (
                    not path.is_relative_to(stage.resolve())
                    or path == stage
                    or path.is_symlink()
                ):
                    raise ValueError("Invalid artifact filename.")
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists() and matches(path, record):
                    continue
                if path.exists() and path.stat().st_size >= record["bytes"]:
                    path.unlink()
                offset = path.stat().st_size if path.exists() else 0
                if record["bytes"] - offset > shutil.disk_usage(stage).free:
                    raise ValueError("Insufficient space to finish this artifact.")
                with path.open("ab") as output:
                    while output.tell() < record["bytes"]:
                        chunk = self.call(
                            pair,
                            book,
                            "chunk",
                            {**p, "file": record["path"], "offset": output.tell()},
                        )
                        data = base64.b64decode(chunk, validate=True)
                        if not data or len(data) > min(
                            262144, record["bytes"] - output.tell()
                        ):
                            raise ValueError("Incomplete artifact transfer.")
                        output.write(data)
                if not matches(path, record):
                    path.unlink()
                    raise ValueError(
                        "Artifact checksum changed. Retry to retrieve the file again."
                    )
            stage.rename(target)
        return {"path": str(target), "files": len(records)}
