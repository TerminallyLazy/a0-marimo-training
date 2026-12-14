import json
import time
from usr.plugins.marimo_training.helpers.decision_jobs import (
    contract,
    validate_input,
    interpret,
)

from usr.plugins.marimo_training.helpers.service import ROOT


def selected(workspace):
    scope = workspace.db.execute(
        "SELECT description FROM decision_purpose WHERE slot=1"
    ).fetchone()
    purpose = scope["description"] if scope else ""
    record = workspace.db.execute(
        "SELECT contract FROM decision_job WHERE slot=1"
    ).fetchone()
    job = json.loads(record[0]) if record else {}
    row = workspace.db.execute(
        "SELECT run,digest FROM decision_binding WHERE slot=1"
    ).fetchone()
    if row:
        return {"source": "notebook", "purpose": purpose, **job, **dict(row)}
    remote = workspace.db.execute(
        "SELECT model,base FROM decision_endpoint WHERE slot=1"
    ).fetchone()
    return (
        {"source": "endpoint", "purpose": purpose, **job, **dict(remote)}
        if remote
        else None
    )


def activate(workspace, p):
    job = contract(p)
    run, purpose = p.get("run"), p.get("purpose")
    row = workspace.db.execute(
        "SELECT n.*,r.spec FROM runs r JOIN notebooks n ON r.notebook=n.id WHERE r.id=?",
        (run,),
    ).fetchone()
    if not row or json.loads(row["spec"])["recipe"] != "decision":
        raise ValueError("Choose a completed decision-model run.")
    if not row["agent"]:
        raise ValueError("Turn on agent execution for the notebook first.")
    book = dict(row)
    pair = workspace.kernel(book)
    try:
        info = workspace.call(pair, book, "decision_version", {"run": run})
        if not any(
            all(
                schema.get(key) == question
                for key, question in job["questions"].items()
            )
            for schema in info["schemas"]
        ):
            raise ValueError(
                "Choose the questions and labels from this adapter’s training set."
            )
    finally:
        pair.close()
    with workspace.db:
        workspace.db.execute(
            "INSERT OR REPLACE INTO decision_job VALUES(1,?)", (json.dumps(job),)
        )
        workspace.db.execute("DELETE FROM decision_endpoint")
        workspace.db.execute(
            "INSERT OR REPLACE INTO decision_purpose VALUES(1,?)",
            (str(purpose).strip()[:300],),
        )
        workspace.db.execute(
            "INSERT OR REPLACE INTO decision_binding VALUES(1,?,?)",
            (run, info["digest"]),
        )
    return selected(workspace)


def endpoint_score(base, key, model, state, questions, *, require_model=False):
    from usr.plugins.marimo_training.helpers.inference import post_inference

    raw = post_inference(
        base, key, "systemone", {"model": model, "state": state, "questions": questions}
    )
    # An advisory must not turn an upstream error or abstention into a score
    # just because the response also contains an answers object.
    if require_model and (
        not isinstance(raw, dict)
        or raw.get("model") != model
        or "error" in raw
        or raw.get("status", "scored") != "scored"
        or raw.get("job", "custom") != "custom"
        or raw.get("execution_authorized", False) is not False
    ):
        raise ValueError("The Decision API did not confirm the advisory result.")
    answers = raw.get("answers")
    if not isinstance(answers, dict) or set(answers) != set(questions):
        raise ValueError("The Decision API returned an incomplete set of answers.")
    for name, q in questions.items():
        item = answers[name]
        if not isinstance(item, dict) or item.get("type") != q.get("type"):
            raise ValueError("Unexpected answer type from the Decision API.")
        if item["type"] == "noul" and isinstance(item.get("noul"), (float, int)):
            yes = item["noul"]
            if not 0 <= yes <= 1:
                raise ValueError("Invalid binary probability.")
            item.setdefault("probabilities", {"true": yes, "false": 1 - yes})
            item.setdefault("answer", yes >= 0.5)
        elif item["type"] == "choice":
            item.setdefault("answer", item.get("choice"))
        elif item["type"] == "score":
            probs = item.get("probabilities") or {}
            if probs:
                item.setdefault("answer", int(max(probs, key=probs.get)))
            else:
                item.setdefault("answer", item.get("score"))
    return {"source": "endpoint", "model": raw.get("model", model), "answers": answers}


def use_endpoint(workspace, p):
    from helpers import secrets
    from usr.plugins.marimo_training.helpers.inference import credential
    from usr.plugins.marimo_training.helpers.service import save_secret

    job = contract(p)
    base, model, key = (
        str(p.get("base", "")).strip().rstrip("/"),
        str(p.get("model", "")).strip(),
        str(p.get("key", "")),
    )
    if not model:
        raise ValueError("Enter the model name shown by the Unsloth Decision API.")
    from usr.plugins.marimo_training.helpers.decision_jobs import CANDIDATES, JOBS

    role = job["job"]
    state = p.get("sample_state")
    if state is None:
        state = {
            field: "Connection check" for field in JOBS[role]
        } or "Connection check"
        if role in CANDIDATES:
            state[CANDIDATES[role]] = list(
                next(iter(job["questions"].values()))["criteria"]
            )
    validate_input(job, role, state, None)
    probe = endpoint_score(base, key, model, state, job["questions"])
    interpret(probe, job, state)
    name = ("DECISION_" + workspace.key.upper() + "_" + credential(base)) if key else ""
    if key:
        manager = (
            secrets.get_project_secrets_manager(workspace.project)
            if workspace.project
            else secrets.get_default_secrets_manager()
        )
        save_secret(manager, name, key)
    with workspace.db:
        workspace.db.execute(
            "INSERT OR REPLACE INTO decision_job VALUES(1,?)", (json.dumps(job),)
        )
        workspace.db.execute("DELETE FROM decision_binding")
        workspace.db.execute(
            "INSERT OR REPLACE INTO decision_purpose VALUES(1,?)",
            (str(p.get("purpose", "")).strip()[:300],),
        )
        workspace.db.execute(
            "INSERT OR REPLACE INTO decision_endpoint VALUES(1,?,?,?)",
            (base, model, name),
        )
    return selected(workspace)


def decide(workspace, state, questions, job, *, require_model=False):
    binding = selected(workspace)
    if not binding:
        raise ValueError(
            "Choose Use for agent decisions on a trained decision adapter in Artifacts."
        )
    questions = validate_input(binding, job, state, questions)
    if job == "tool_selection":
        from helpers import tool_policy

        allowed = state["allowed_tools"]
        available = {
            row["name"]
            for row in tool_policy.get_tool_catalog(workspace.agent)
            if row.get("available")
        }
        available.update(tool_policy.NON_CONFIGURABLE_TOOLS)
        # The framework separately checks action-specific permissions on invocation.
        if any(
            name not in available
            or not tool_policy.resolve_tool(workspace.agent, name).allowed
            for name in allowed
        ):
            raise ValueError(
                "The candidate list includes a tool unavailable to the acting agent."
            )
    if (
        state is None
        or not isinstance(questions, dict)
        or not 1 <= len(questions) <= 64
    ):
        raise ValueError("Provide a state and one to 64 named questions.")
    request = {"state": state, "questions": questions}
    if len(json.dumps(request, allow_nan=False).encode()) > 250000:
        raise ValueError("Use a smaller decision input.")
    if binding["source"] == "endpoint":
        from helpers import secrets

        row = workspace.db.execute(
            "SELECT * FROM decision_endpoint WHERE slot=1"
        ).fetchone()
        if (
            not row
            or row["base"] != binding["base"]
            or row["model"] != binding["model"]
        ):
            raise ValueError("The active decision model changed. Try again.")
        key = (
            secrets.get_secrets_manager(workspace.context)
            .load_secrets()
            .get(row["secret"], "")
            if row["secret"]
            else ""
        )
        result = endpoint_score(
            row["base"], key, row["model"], state, questions, require_model=require_model
        )
        if binding != selected(workspace):
            raise ValueError("The active decision model changed. Try again.")
        return interpret(result, binding, state)
    row = workspace.db.execute(
        "SELECT n.* FROM notebooks n JOIN runs r ON n.id=r.notebook WHERE r.id=?",
        (binding["run"],),
    ).fetchone()
    if not row or not row["agent"]:
        raise ValueError(
            "Agent execution was turned off for the selected decision notebook."
        )
    book = dict(row)
    pair = workspace.kernel(book)
    try:
        params = {
            **binding,
            "server": (ROOT / "runtime/decision_server.py").read_text(),
        }
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            reply = workspace.call(pair, book, "decision_prepare", params)
            if reply.get("ready"):
                break
            time.sleep(1.5)
        else:
            raise ValueError(
                "The decision model is still loading. Try again when the notebook is ready."
            )
        result = workspace.call(pair, book, "decision_score", {**binding, **request})
        if result.get("error"):
            raise ValueError(result["error"])
        if binding != selected(workspace):
            raise ValueError("The active decision model changed. Try again.")
        return interpret({**binding, "answers": result["answers"]}, binding, state)
    finally:
        pair.close()
