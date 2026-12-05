"""Serve the native marimo editor under an isolated iframe, including its live socket."""

import asyncio
from contextlib import suppress
from dataclasses import dataclass
from secrets import token_urlsafe
from threading import Lock
from time import monotonic
from urllib.parse import urlencode, urlsplit

import aiohttp
from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response
from starlette.websockets import WebSocket, WebSocketDisconnect

PREFIX = "/training-notebook/"
_lock = Lock()
_tickets = {}


@dataclass
class Editor:
    base: str
    token: str
    file: str
    last: float
    issued: float


def launch(workspace, book):
    from contextlib import closing

    attach_to_running_server()
    with closing(workspace.kernel(book)) as pair:
        session = next(
            (s for s in pair.sessions() if s["notebook_id"] == book["remote"]), None
        )
        if not session:
            raise ValueError("Reconnect this notebook to open its editor.")
        file = session.get("filename") or session.get("path") or book["name"]
        now = monotonic()
        editor = Editor(
            str(pair.client.base_url).rstrip("/"),
            pair.client.headers.get("authorization", ""),
            file,
            now,
            now,
        )
    key = token_urlsafe(32)
    with _lock:
        for old, entry in list(_tickets.items()):
            if now - entry.last > 1800 or now - entry.issued > 28800:
                del _tickets[old]
        _tickets[key] = editor
    return {"src": PREFIX + key + "/?" + urlencode({"file": file})}


def revoke_editors():
    with _lock:
        _tickets.clear()


def lookup(key):
    with _lock:
        entry = _tickets.get(key)
        now = monotonic()
        if entry and now - entry.last <= 1800 and now - entry.issued <= 28800:
            entry.last = now
            return entry
        _tickets.pop(key, None)


# marimo uses browser storage for editor preferences. In a sandboxed iframe these
# preferences are per frame, while the notebook itself is saved on its real kernel.
FRAME_STORAGE = """<script>
for (const name of ['localStorage', 'sessionStorage']) {
  try { window[name].length; } catch {
    const entries = new Map();
    Object.defineProperty(window, name, {value:{
      get length() {return entries.size}, key:i=>[...entries.keys()][i]??null,
      getItem:k=>entries.get(String(k))??null, setItem:(k,v)=>entries.set(String(k),String(v)),
      removeItem:k=>entries.delete(String(k)), clear:()=>entries.clear()
    }});
  }
}
const ready = new MutationObserver(() => {
  if (document.querySelector(".cm-content, marimo-cell, [data-testid=cell], #root main")) {
    ready.disconnect();
    parent.postMessage("marimo-training-editor-ready","*");
  }
});
ready.observe(document.documentElement,{childList:true,subtree:true});
</script>"""
CORS = {
    "Access-Control-Allow-Origin": "null",
    "Access-Control-Allow-Credentials": "true",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}
POLICY = "sandbox allow-scripts allow-forms allow-downloads; frame-ancestors 'self'; object-src 'none'; worker-src blob: 'self'"


async def socket_proxy(ws, session, url, headers):
    async with session.ws_connect(
        url, headers=headers, max_msg_size=32 * 1024 * 1024
    ) as upstream:
        await ws.accept()

        async def send_up():
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    return
                if message.get("text") is not None:
                    await upstream.send_str(message["text"])
                elif message.get("bytes") is not None:
                    await upstream.send_bytes(message["bytes"])

        async def send_down():
            async for message in upstream:
                if message.type == aiohttp.WSMsgType.TEXT:
                    await ws.send_text(message.data)
                elif message.type == aiohttp.WSMsgType.BINARY:
                    await ws.send_bytes(message.data)
                else:
                    break

        tasks = [asyncio.create_task(f()) for f in (send_up, send_down)]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


async def gateway(scope, receive, send):
    ws = WebSocket(scope, receive, send) if scope["type"] == "websocket" else None
    key, _, path = scope["path"][len(PREFIX) :].partition("/")
    client = ws or Request(scope, receive)
    entry = lookup(key)
    origin = client.headers.get("origin")
    if (
        not entry
        or origin not in (None, "null")
        or any(p in {".", ".."} for p in path.split("/"))
        or "\\" in path
    ):
        if ws:
            return await ws.close(code=1008)
        return await PlainTextResponse(
            "Reopen the notebook in Model Training.", status_code=403
        )(scope, receive, send)
    if not ws and client.method == "OPTIONS":
        return await Response(
            headers={
                **CORS,
                "Access-Control-Allow-Methods": "GET, HEAD, POST, PUT, PATCH, DELETE, OPTIONS",
                "Access-Control-Allow-Headers": client.headers.get(
                    "access-control-request-headers", ""
                ),
            }
        )(scope, receive, send)
    query = list(client.query_params.multi_items())
    if not path or any(k == "file" for k, _ in query):
        query = [(k, v) for k, v in query if k != "file"] + [("file", entry.file)]
    from urllib.parse import quote

    url = (
        entry.base
        + "/"
        + quote(path, safe="/@:-")
        + ("?" + urlencode(query) if query else "")
    )
    headers = {
        k: v
        for k, v in client.headers.items()
        if k.lower().startswith(("marimo-", "x-marimo-"))
        or k.lower()
        in {
            "accept",
            "content-type",
            "range",
            "idempotency-key",
            "if-match",
            "if-none-match",
        }
    }
    if entry.token:
        headers["Authorization"] = entry.token
    upstream = urlsplit(entry.base)
    headers["Origin"] = upstream.scheme + "://" + upstream.netloc
    try:
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=12, sock_read=120),
            cookie_jar=aiohttp.DummyCookieJar(),
        ) as session:
            if ws:
                try:
                    await socket_proxy(ws, session, url, headers)
                finally:
                    with suppress(RuntimeError, WebSocketDisconnect):
                        await ws.close()
                return
            async with session.request(
                client.method,
                url,
                headers=headers,
                data=client.stream() if client.method not in ("GET", "HEAD") else None,
                allow_redirects=False,
            ) as response:
                if 300 <= response.status < 400:
                    return await PlainTextResponse(
                        "This runtime requires a fresh editor connection.",
                        status_code=409,
                        headers=CORS,
                    )(scope, receive, send)
                media = response.headers.get("Content-Type", "application/octet-stream")
                outgoing = {
                    **CORS,
                    "Content-Type": media,
                    "X-Content-Type-Options": "nosniff",
                    "Content-Security-Policy": POLICY,
                }
                if path.startswith("assets/") and response.status == 200:
                    outgoing["Cache-Control"] = "private, max-age=86400, immutable"
                if media.startswith("text/html") and not path:
                    body = (await response.text()).replace(
                        "<head>", "<head>" + FRAME_STORAGE, 1
                    )
                    # The opaque editor cannot register a service worker on Agent Zero.
                    body = body.replace(
                        "if ('serviceWorker' in navigator)", "if (false)"
                    )
                    return await Response(
                        body, status_code=response.status, headers=outgoing
                    )(scope, receive, send)
                await send(
                    {
                        "type": "http.response.start",
                        "status": response.status,
                        "headers": [
                            (k.lower().encode(), v.encode("latin-1"))
                            for k, v in outgoing.items()
                        ],
                    }
                )
                async for chunk in response.content.iter_chunked(131072):
                    await send(
                        {"type": "http.response.body", "body": chunk, "more_body": True}
                    )
                await send({"type": "http.response.body", "body": b""})
    except (aiohttp.ClientError, TimeoutError, OSError):
        if not ws:
            return await PlainTextResponse(
                "The notebook runtime is unreachable. Reconnect it in Model Training.",
                status_code=502,
                headers=CORS,
            )(scope, receive, send)


def with_editor(app):
    async def dispatch(scope, receive, send):
        if scope["type"] in {"http", "websocket"} and scope["path"].startswith(PREFIX):
            # Agent Zero refreshes plugin modules on install. Resolve the same module
            # that just issued this editor session, including after a live update.
            from usr.plugins.marimo_training.helpers.editor import (
                gateway as current_gateway,
            )

            return await current_gateway(scope, receive, send)
        return await app(scope, receive, send)

    dispatch._marimo_training_editor = True
    return dispatch


def attach_to_running_server():
    """An install in a running WebUI takes effect on the first editor request."""
    from helpers import process

    server = getattr(process.get_server(None), "_server", None)
    app = getattr(getattr(server, "config", None), "app", None)
    if app is None or getattr(app, "_marimo_training_editor", False):
        return
    while app is not None:
        if hasattr(app, "other_asgi_app"):
            with _lock:
                target = app.other_asgi_app
                if not getattr(target, "_marimo_training_editor", False):
                    app.other_asgi_app = with_editor(target)
            return
        app = getattr(app, "app", None)


def install_routes():
    from helpers.ui_server import UiServerRuntime

    if getattr(UiServerRuntime, "_training_editor_installed", False):
        return
    original = UiServerRuntime.build_asgi_app

    def build(runtime, *args, **kwargs):
        return with_editor(original(runtime, *args, **kwargs))

    UiServerRuntime.build_asgi_app = build
    UiServerRuntime._training_editor_installed = True
