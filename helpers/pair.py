"""marimo 0.26 host catalog and the same session/execute transport as marimo pair."""

import json
from urllib.parse import quote, urlsplit
from uuid import uuid4

import httpx


def clean_url(raw):
    url = str(raw).strip().rstrip("/")
    parts = urlsplit(url)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
    ):
        raise ValueError("Enter the Pair server URL. Enter its token separately.")
    if parts.scheme == "http" and parts.hostname not in {
        "localhost",
        "127.0.0.1",
        "::1",
        "host.docker.internal",
    }:
        raise ValueError("Use HTTPS for a network notebook server.")
    return url.removesuffix("/api/marimo/v1")


class Pair:
    def __init__(self, url, token, host_token=None):
        self.host_headers = (
            {"Authorization": "Bearer " + host_token} if host_token else {}
        )
        self.client = httpx.Client(
            base_url=url.rstrip("/") + "/",
            timeout=httpx.Timeout(90, connect=8),
            trust_env=False,
            follow_redirects=False,
            headers={"Authorization": "Bearer " + token} if token else {},
        )

    def close(self):
        self.client.close()

    def check(self, reply):
        if not reply.is_success:
            raise ValueError(
                f"Notebook server returned HTTP {reply.status_code}. Check pairing, notebook access and runtime state."
            )

    def events(self, reply, limit=4_000_000):
        self.check(reply)
        kind, data, size = "", [], 0
        for line in reply.iter_lines():
            size += len(line)
            if size > limit:
                raise ValueError(
                    "Notebook response exceeded the output limit. Request a smaller slice."
                )
            if line.startswith("event:"):
                kind = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].lstrip())
            elif not line and data:
                yield kind, json.loads("\n".join(data))
                kind, data = "", []

    def catalog(self):
        with self.client.stream(
            "GET", "api/marimo/v1/events", headers=self.host_headers
        ) as stream:
            catalog = {"projects": [], "notebooks": []}
            for kind, event in self.events(stream):
                if kind in {"project", "notebook"}:
                    catalog[kind + "s"].append(event[kind])
                elif kind == "ready":
                    return catalog
        raise ValueError("No marimo host catalog received.")

    def mutate(self, method, route, body=None):
        reply = self.client.request(
            method,
            "api/marimo/v1/" + route,
            headers={**self.host_headers, "Idempotency-Key": str(uuid4())},
            json=body,
        )
        self.check(reply)
        return reply.json() if reply.content else {}

    def sessions(self):
        reply = self.client.get("api/sessions")
        self.check(reply)
        result = []
        for key, raw in reply.json().items():
            stable = raw.get("session_id")
            logical = (
                raw.get("notebook_id")
                or raw.get("path")
                or raw.get("filename")
                or stable
                or key
            )
            result.append(
                {
                    **raw,
                    "notebook_id": logical,
                    "session_id": stable or key,
                    "id_header": "Marimo-Stable-Session-Id"
                    if stable
                    else "Marimo-Session-Id",
                }
            )
        return result

    def execute(self, notebook, code):
        sessions = [s for s in self.sessions() if s.get("notebook_id") == notebook]
        if len(sessions) != 1:
            raise ValueError(
                "Open the selected notebook runtime and reconnect to its current Pair session."
            )
        headers = {
            sessions[0]["id_header"]: sessions[0]["session_id"],
            "Marimo-Client": "marimo-pair-execute",
        }
        stdout, stderr = [], []
        with self.client.stream(
            "POST", "api/kernel/execute", json={"code": code}, headers=headers
        ) as stream:
            for kind, event in self.events(stream):
                if kind == "stdout":
                    stdout.append(event["data"])
                elif kind == "stderr":
                    stderr.append(event["data"])
                elif kind == "done":
                    if not event.get("success"):
                        raise ValueError(
                            (
                                "".join(stderr)
                                or str(
                                    event.get("output") or "Notebook execution failed"
                                )
                            )[-2400:]
                        )
                    return {
                        "stdout": "".join(stdout),
                        "stderr": "".join(stderr),
                        "output": event.get("output"),
                    }
        raise ValueError(
            "Notebook disconnected before confirming execution. Inspect its state before retrying."
        )

    def value(self, notebook, code):
        result = self.execute(notebook, code)
        for line in reversed(result["stdout"].splitlines()):
            if line.startswith("A0_RESULT="):
                return json.loads(line.removeprefix("A0_RESULT="))
        raise ValueError(
            "Notebook operation returned without its result. Refresh before retrying."
        )

    def runtime(self, notebook):
        return self.mutate(
            "PUT", "notebooks/" + quote(notebook, safe="") + "/runtime", {}
        )
