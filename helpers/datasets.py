"""Build local, reviewable training datasets from Agent Zero's saved sources."""

import base64
import hashlib
import itertools
import json
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from helpers import files, projects, secrets
from usr.plugins.marimo_training.runtime.notebook import validate_decision

INSTANCE = uuid.uuid4().hex
FORMATS = {"instruction", "text", "decision"}
EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".rst",
    ".csv",
    ".json",
    ".jsonl",
    ".pdf",
    ".html",
    ".htm",
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS mt_drafts(id TEXT PRIMARY KEY,name TEXT,format TEXT,questions TEXT,status TEXT,created REAL,done INTEGER,total INTEGER,duplicates INTEGER,issues TEXT,instance TEXT);
CREATE TABLE IF NOT EXISTS mt_examples(id INTEGER PRIMARY KEY,draft TEXT,source TEXT,origin TEXT,group_id TEXT,fingerprint TEXT,payload TEXT,included INTEGER,version INTEGER DEFAULT 0,UNIQUE(draft,fingerprint));
CREATE INDEX IF NOT EXISTS mt_draft_rows ON mt_examples(draft,id);
CREATE TABLE IF NOT EXISTS mt_exports(id TEXT PRIMARY KEY,draft TEXT,filename TEXT,rows INTEGER,digest TEXT,created REAL);
"""


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def inventory(w, scope):
    if scope not in {"current", "all"}:
        raise ValueError("Choose a source scope.")
    result = {}

    def add(kind, name, path, project):
        source = digest(kind + ":" + str(path))
        result[source] = {
            "id": source,
            "kind": kind,
            "name": name,
            "path": path,
            "project": project or "",
        }

    for path in Path(files.get_abs_path("usr/chats")).glob("*/chat.json"):
        if path.is_symlink() or path.parent.is_symlink():
            continue
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        project = (data.get("data") or {}).get(projects.CONTEXT_DATA_KEY_PROJECT)
        if scope == "current" and (
            project != w.project if w.project else data.get("id") != w.context.id
        ):
            continue
        add(
            "chat",
            str(data.get("name") or data.get("id") or path.parent.name),
            path,
            project,
        )
    from plugins._memory.helpers.memory import abs_knowledge_dir

    dirs = []
    if scope == "all":
        dirs.extend((Path(abs_knowledge_dir(k)), None) for k in ("custom", "default"))
    else:
        for k in w.context.agent0.config.knowledge_subdirs:
            if k.startswith("projects/") and k[9:] != w.project:
                continue
            dirs.append(
                (
                    Path(abs_knowledge_dir(k)),
                    w.project if k.startswith("projects/") else None,
                )
            )
    if scope == "all":
        for proj in Path(files.get_abs_path(projects.PROJECTS_PARENT_DIR)).glob("*"):
            if proj.is_dir() and not proj.is_symlink():
                dirs.append((proj / projects.PROJECT_META_DIR / "knowledge", proj.name))
    elif w.project:
        dirs.append(
            (Path(projects.get_project_meta(w.project, "knowledge")), w.project)
        )
    for root, project in dirs:
        if root.is_symlink() or not root.is_dir():
            continue
        for path in root.rglob("*"):
            rel = path.relative_to(root)
            if (
                any(s.startswith(".") for s in rel.parts)
                or path.is_symlink()
                or not path.is_file()
                or path.suffix.lower() not in EXTENSIONS
            ):
                continue
            if not path.resolve().is_relative_to(root.resolve()):
                continue
            add("knowledge", str(rel), path, project)
    return result


def chat_pairs(data):
    # The native log contains the final user-facing response and omits private reasoning here.
    def pair(events):
        pending = ""
        for role, text in events:
            if not isinstance(text, str) or not text.strip():
                continue
            if role == "user":
                pending = text
            elif pending:
                yield pending, text
                pending = ""

    logs = (data.get("log") or {}).get("logs", [])
    log_events = (
        (x.get("type"), x.get("content"))
        for x in logs
        if x.get("type") in {"user", "response"}
        and x.get("agentno", 0) in (None, 0)
        and (x.get("kvps") or {}).get("finished") is not False
    )

    # Retained native history can predate the bounded UI log. Read conversation messages,
    # ignoring internal/system/tool-result payloads and using only actual final replies.
    def history_events():
        agents = data.get("agents") or []
        if not agents:
            return
        history = agents[0].get("history") or {}
        if isinstance(history, str):
            history = json.loads(history or "{}")

        def walk(node):
            if isinstance(node, list):
                for n in node:
                    yield from walk(n)
            elif isinstance(node, dict):
                if node.get("_cls") == "Message":
                    yield node
                    return
                for key in ("bulks", "topics", "current", "messages"):
                    yield from walk(node.get(key))

        for msg in walk(history):
            content = msg.get("content")
            if isinstance(content, str):
                try:
                    content = json.loads(content)
                except ValueError:
                    continue
            if not isinstance(content, dict):
                continue
            if (
                not msg.get("ai")
                and not (msg.get("metadata") or {}).get("initial_seed")
                and "user_message" in content
            ):
                yield "user", content["user_message"]
            elif msg.get("ai") and content.get("tool_name") == "response":
                args = content.get("tool_args") or {}
                yield "response", args.get("text") or args.get("message")

    seen = set()
    for prompt, reply in itertools.chain(pair(history_events()), pair(log_events)):
        key = digest(prompt + "\0" + reply)
        if key not in seen:
            seen.add(key)
            yield prompt, reply


def examples(source, kind, qs):
    path = source["path"]
    if source["kind"] == "chat":
        turns = chat_pairs(json.loads(path.read_text()))
    else:
        from plugins._memory.helpers.knowledge_import import _load_documents

        ext = path.suffix.lower().lstrip(".")
        passages = _load_documents(str(path), "html" if ext == "htm" else ext)
        turns = (("", doc.page_content) for doc in passages if doc.page_content.strip())
    for i, (user, answer) in enumerate(turns, 1):
        origin = ("Turn " if source["kind"] == "chat" else "Passage ") + str(i)
        if kind == "text":
            row = {"text": (user + "\n\n" + answer if user else answer)}
        elif kind == "instruction":
            row = {
                "messages": [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": answer},
                ]
            }
        else:
            row = {"state": user or answer, "questions": qs, "gold": {}}
        yield origin, row, kind != "decision" and (kind != "instruction" or bool(user))


def clean(row, manager, extra):
    def scrub(s):
        if isinstance(s, str):
            s = manager.mask_values(s, placeholder="[redacted]")
            if extra:
                s = extra.mask_values(s, placeholder="[redacted]")
            s = re.sub(r"(?i)\b(Bearer\s+)[A-Za-z0-9_.~+/-]{8,}=?", r"\1[redacted]", s)
            s = re.sub(
                r"\b(?:sk-[A-Za-z0-9_-]{15,}|gh[pousr]_[A-Za-z0-9_]{15,}|hf_[A-Za-z0-9]{14,})\b",
                "[redacted]",
                s,
            )
            return re.sub(
                r"(?is)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
                "[redacted]",
                s,
            )
        if isinstance(s, dict):
            return {k: scrub(v) for k, v in s.items()}
        if isinstance(s, list):
            return [scrub(x) for x in s]
        return s

    return scrub(row)


def validate(row, kind):
    if not isinstance(row, dict):
        raise ValueError("Each example must be a JSON object.")
    if kind == "decision":
        validate_decision(row)
        return
    if kind == "text" and isinstance(row.get("text"), str) and row["text"].strip():
        return
    if kind == "instruction":
        items = row.get("messages")
        if (
            isinstance(items, list)
            and len(items) >= 2
            and all(isinstance(m, dict) for m in items)
            and items[-1].get("role") == "assistant"
            and any(m.get("role") == "user" for m in items)
            and all(
                m.get("role") in {"user", "assistant", "system"}
                and isinstance(m.get("content"), str)
                and m["content"].strip()
                for m in items
            )
        ):
            return
    raise ValueError("Complete the example before including it.")


def build(dbpath, draft, sources, kind, qs, manager):
    db = sqlite3.connect(dbpath, timeout=30)
    issues = []
    duplicates = 0
    try:
        for index, source in enumerate(sources, 1):
            try:
                extra = (
                    secrets.get_project_secrets_manager(source["project"])
                    if source["project"]
                    else None
                )
                count = 0
                with db:
                    for origin, row, include in examples(source, kind, qs):
                        row = clean(row, manager, extra)
                        payload = json.dumps(row, ensure_ascii=False, sort_keys=True)
                        cur = db.execute(
                            "INSERT OR IGNORE INTO mt_examples(draft,source,origin,group_id,fingerprint,payload,included) VALUES(?,?,?,?,?,?,?)",
                            (
                                draft,
                                source["name"],
                                origin,
                                source["id"],
                                digest(payload),
                                payload,
                                int(include),
                            ),
                        )
                        duplicates += cur.rowcount == 0
                        count += 1
                if count == 0:
                    issues.append(source["name"] + " — no completed examples")
            except Exception as exc:
                issues.append(
                    source["name"]
                    + " — could not read source ("
                    + type(exc).__name__
                    + ")"
                )
            with db:
                db.execute(
                    "UPDATE mt_drafts SET done=?,duplicates=?,issues=? WHERE id=?",
                    (index, duplicates, json.dumps(issues), draft),
                )
        with db:
            db.execute("UPDATE mt_drafts SET status='review' WHERE id=?", (draft,))
    except Exception:
        with db:
            db.execute("UPDATE mt_drafts SET status='interrupted' WHERE id=?", (draft,))
    finally:
        db.close()


def view(w, draft, page=0):
    row = w.db.execute("SELECT * FROM mt_drafts WHERE id=?", (draft,)).fetchone()
    if row is None:
        raise ValueError("Dataset draft is unavailable.")
    out = dict(row)
    out.pop("instance")
    if row["status"] == "building" and row["instance"] != INSTANCE:
        out["status"] = "interrupted"
    count, included = w.db.execute(
        "SELECT COUNT(*),COALESCE(SUM(included),0) FROM mt_examples WHERE draft=?",
        (draft,),
    ).fetchone()
    page = max(0, min(int(page), (count - 1) // 8))
    rows = w.db.execute(
        "SELECT id,source,origin,payload,included,version FROM mt_examples WHERE draft=? ORDER BY id LIMIT 8 OFFSET ?",
        (draft, page * 8),
    )
    out.update(
        count=count,
        included=included,
        page=page,
        questions=json.loads(out["questions"]),
        issues=json.loads(out["issues"]),
        examples=[{**dict(r), "payload": json.loads(r["payload"])} for r in rows],
    )
    out["exports"] = [
        dict(x)
        for x in w.db.execute(
            "SELECT id,filename,rows,digest FROM mt_exports WHERE draft=? ORDER BY created DESC",
            (draft,),
        )
    ]
    return out


def exported(w, key):
    row = w.db.execute("SELECT * FROM mt_exports WHERE id=?", (key,)).fetchone()
    if not row:
        raise ValueError("Save a reviewed dataset first.")
    path = w.data / "datasets" / row["id"] / row["filename"]
    if not path.is_file():
        raise ValueError("Dataset file is unavailable.")
    return path


def operate(w, action, p):
    w.db.executescript(SCHEMA)
    if action == "dataset_list":
        return [
            dict(r)
            for r in w.db.execute(
                "SELECT id,name,format,status FROM mt_drafts ORDER BY created DESC"
            )
        ]
    if action == "dataset_sources":
        return [
            {k: v for k, v in item.items() if k != "path"}
            for item in inventory(w, p.get("scope", "current")).values()
        ]
    draft = p.get("draft", "")
    if action == "dataset_build":
        kind = p.get("format")
        name = str(p.get("name", "")).strip()
        if kind not in FORMATS or not name or len(name) > 100:
            raise ValueError("Enter a dataset name and choose a format.")
        qs = p.get("questions") or {}
        if kind == "decision":
            from usr.plugins.marimo_training.helpers.decision_jobs import contract

            contract({"job": "custom", "purpose": "Dataset labeling", "questions": qs})
        available = inventory(w, p.get("scope", "current"))
        chosen = p.get("sources")
        if (
            not isinstance(chosen, list)
            or not chosen
            or any(s not in available for s in chosen)
        ):
            raise ValueError("Choose sources available in this scope.")
        sources = [available[k] for k in dict.fromkeys(chosen)]
        draft = uuid.uuid4().hex
        with w.db:
            w.db.execute(
                "INSERT INTO mt_drafts VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    draft,
                    name,
                    kind,
                    json.dumps(qs),
                    "building",
                    time.time(),
                    0,
                    len(sources),
                    0,
                    "[]",
                    INSTANCE,
                ),
            )
        manager = secrets.get_secrets_manager(w.context)
        threading.Thread(
            target=build,
            args=(w.home / "control.sqlite", draft, sources, kind, qs, manager),
            daemon=True,
        ).start()
        return view(w, draft)
    if action == "dataset_view":
        return view(w, draft, p.get("page", 0))
    if action == "dataset_edit":
        with w.db:
            row = w.db.execute(
                "SELECT d.format,d.questions,e.version FROM mt_examples e JOIN mt_drafts d ON d.id=e.draft WHERE e.draft=? AND e.id=? AND d.status='review'",
                (draft, p.get("id")),
            ).fetchone()
            if not row:
                raise ValueError("Choose an example from a completed draft.")
            payload = p.get("payload")
            include = p.get("included") is True
            if not isinstance(payload, dict) or len(json.dumps(payload)) > 1000000:
                raise ValueError("Enter a valid example.")
            if row["format"] == "decision" and payload.get("questions") != json.loads(
                row["questions"]
            ):
                raise ValueError("Use the draft's saved decision questions.")
            if include:
                validate(payload, row["format"])
            cursor = w.db.execute(
                "UPDATE mt_examples SET payload=?,included=?,version=version+1 WHERE id=? AND draft=? AND version=?",
                (
                    json.dumps(
                        clean(payload, secrets.get_secrets_manager(w.context), None),
                        ensure_ascii=False,
                    ),
                    int(include),
                    p["id"],
                    draft,
                    p.get("version"),
                ),
            )
            if not cursor.rowcount:
                raise ValueError("This example changed. Reopen it before saving.")
        return view(w, draft, p.get("page", 0))
    if action == "dataset_save":
        import tempfile

        meta = w.db.execute(
            "SELECT * FROM mt_drafts WHERE id=? AND status='review'", (draft,)
        ).fetchone()
        if not meta:
            raise ValueError("Wait for source processing to finish.")
        folder = w.data / "datasets"
        folder.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^A-Za-z0-9_.-]+", "-", meta["name"]).strip(".-") or "dataset"
        filename = (
            "sources-dataset" if name.lower() == "sources" else name[:70]
        ) + ".jsonl"
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            tmp = Path(tmp)
            hasher = hashlib.sha256()
            count = 0
            with (
                (tmp / filename).open("wb") as dest,
                (tmp / "sources.jsonl").open("w") as refs,
            ):
                for r in w.db.execute(
                    "SELECT source,origin,group_id,payload FROM mt_examples WHERE draft=? AND included=1 ORDER BY id",
                    (draft,),
                ):
                    value = json.loads(r["payload"])
                    validate(value, meta["format"])
                    value["_a0_source_group"] = r["group_id"]
                    line = (json.dumps(value, ensure_ascii=False) + "\n").encode()
                    dest.write(line)
                    hasher.update(line)
                    count += 1
                    refs.write(
                        json.dumps(
                            {
                                "row": count,
                                "source": r["source"],
                                "location": r["origin"],
                                "group": r["group_id"],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            if not count:
                raise ValueError("Include at least one reviewed example first.")
            sha = hasher.hexdigest()
            key = digest(draft + sha)
            target = folder / key
            if not target.exists():
                try:
                    tmp.rename(target)
                except OSError:
                    if not target.is_dir():
                        raise
            with w.db:
                w.db.execute(
                    "INSERT OR IGNORE INTO mt_exports VALUES(?,?,?,?,?,?)",
                    (key, draft, filename, count, sha, time.time()),
                )
        return view(w, draft, p.get("page", 0))
    if action == "dataset_send":
        path = exported(w, p.get("export"))
        upload_id = uuid.uuid4().hex
        name = path.stem[:55] + "-" + upload_id[:10] + ".jsonl"
        with path.open("rb") as stream:
            offset = 0
            size = path.stat().st_size
            book = w.db.execute(
                "SELECT * FROM notebooks WHERE id=?", (p.get("notebook"),)
            ).fetchone()
            if not book:
                raise ValueError("Select the destination notebook.")
            from contextlib import closing

            book = dict(book)
            with closing(w.kernel(book)) as pair:
                while chunk := stream.read(196608):
                    result = w.call(
                        pair,
                        book,
                        "upload",
                        {
                            "name": name,
                            "upload": upload_id,
                            "offset": offset,
                            "chunk": base64.b64encode(chunk).decode(),
                            "last": offset + len(chunk) == size,
                        },
                    )
                    offset += len(chunk)
        return {"path": result["path"]}
    raise ValueError("Unknown dataset operation.")
