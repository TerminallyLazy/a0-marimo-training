"""Read-only discovery for models in the training canvas."""

import ipaddress
import os
import re
import socket
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from helpers.providers import get_provider_config
from plugins._model_config.helpers import model_config

LOCAL = {"ollama": ("Ollama", 11434), "lm_studio": ("LM Studio", 1234)}
HUB = "https://huggingface.co/api/models"
REPO = re.compile(r"[\w.-]+/[\w.-]+")


def server_base(value):
    parts = urlsplit(value.strip())
    host = parts.hostname or ""
    if (
        parts.scheme not in {"http", "https"}
        or not host
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
    ):
        raise ValueError("Enter a server URL such as http://localhost:11434.")
    # Reading port also validates its range before a malformed preset can break discovery.
    if parts.port == 0:
        raise ValueError("Choose a valid server port.")
    try:
        local = ipaddress.ip_address(host).is_private
    except ValueError:
        local = (
            "." not in host
            or host.endswith(".local")
            or host in {"host.docker.internal", "host.containers.internal"}
        )
    if parts.scheme == "http" and not local:
        raise ValueError("Use HTTPS for a remote model server.")
    path = parts.path.rstrip("/")
    for suffix in ("/api/v1", "/api/v0", "/v1", "/api"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    return parts._replace(path=path).geturl()


def docker_gateway():
    # Linux bridge containers may have no host.docker.internal DNS record.
    try:
        for row in Path("/proc/net/route").read_text().splitlines()[1:]:
            fields = row.split()
            if len(fields) >= 4 and fields[1] == "00000000" and int(fields[3], 16) & 2:
                return socket.inet_ntoa(bytes.fromhex(fields[2])[::-1])
    except (OSError, ValueError):
        pass
    return None


def connection_candidates(agent, source, custom):
    import models
    from helpers import runtime

    provider = get_provider_config("chat", source) or {}
    selected = model_config.get_effective_config(agent)
    slots = list(selected.values())
    for preset in model_config.get_presets():
        slots.extend(
            preset.get(slot) for slot in model_config.PRESET_SLOT_CONFIG_SECTIONS
        )
    # A key belongs to its configured endpoint. Discovered aliases get no credentials.
    endpoints = {}
    service_key = models.get_api_key(source)

    def add(value, key=None):
        if not value:
            return
        try:
            url = server_base(value)
        except ValueError:
            return
        if url not in endpoints or (key and not endpoints[url]):
            endpoints[url] = key

    for slot in slots:
        if isinstance(slot, dict) and slot.get("provider") == source:
            add(
                slot.get("api_base"),
                slot.get("api_key") or (service_key if not endpoints else None),
            )
    env_names = (
        ("OLLAMA_API_BASE", "OLLAMA_HOST")
        if source == "ollama"
        else ("LM_STUDIO_API_BASE", "LM_STUDIO_HOST")
    )
    port = LOCAL[source][1]
    for name in env_names:
        value = os.environ.get(name, "").strip()
        if value:
            if "://" not in value:
                value = "http://" + value
            try:
                parts = urlsplit(value)
                if parts.hostname in {"0.0.0.0", "::"}:
                    value = f"http://127.0.0.1:{parts.port or port}"
            except ValueError:
                continue
            add(value, service_key if not endpoints else None)
    add(
        provider.get("models_list", {}).get("default_base")
        or provider.get("kwargs", {}).get("api_base"),
        service_key if not endpoints else None,
    )
    if custom:
        base = server_base(custom)
        return {base: endpoints.get(base)}

    in_container = (
        runtime.is_dockerized()
        or Path("/.dockerenv").is_file()
        or Path("/run/.containerenv").is_file()
    )
    hosts = ["127.0.0.1", "[::1]"]
    if in_container:
        hosts = [
            "host.docker.internal",
            *hosts,
            "host.containers.internal",
            docker_gateway(),
            *(["ollama"] if source == "ollama" else ["lmstudio", "lm-studio"]),
        ]
        for base in list(endpoints):
            parts = urlsplit(base)
            if parts.hostname in {"localhost", "127.0.0.1", "::1"} and parts.port:
                add(
                    parts._replace(netloc=f"host.docker.internal:{parts.port}").geturl()
                )
    for host in hosts:
        if host:
            add(f"http://{host}:{port}")
    return endpoints


def server_rows(client, base, source, key):
    headers = (
        {"Authorization": "Bearer " + key}
        if key and key not in {"None", "lm-studio", "ollama"}
        else {}
    )
    routes = (
        ["/api/tags"]
        if source == "ollama"
        else ["/api/v1/models", "/api/v0/models", "/v1/models"]
    )
    for route in routes:
        reply = client.get(base + route, headers=headers)
        if reply.status_code == 404 and route != routes[-1]:
            continue
        reply.raise_for_status()
        data = reply.json()
        field = "models" if route in {"/api/tags", "/api/v1/models"} else "data"
        if not isinstance(data, dict) or not isinstance(data.get(field), list):
            raise ValueError("Unrecognized server catalog.")
        rows = []
        for item in data[field]:
            if not isinstance(item, dict):
                raise ValueError("Unrecognized model entry.")
            if source == "ollama":
                name = item.get("name") or item.get("model")
                fmt = (item.get("details") or {}).get("format") or "GGUF"
                size = item.get("size")
            else:
                name = item.get("key") or item.get("id")
                quant = item.get("quantization")
                fmt = (
                    item.get("format")
                    or (quant.get("name") if isinstance(quant, dict) else quant)
                    or "Local model"
                )
                size = item.get("size_bytes")
            if not isinstance(name, str) or not name:
                raise ValueError("Unrecognized model entry.")
            rows.append(
                {
                    "id": name,
                    "format": str(fmt).upper() if source == "ollama" else str(fmt),
                    "size": size,
                    "hint": name.removeprefix("hf.co/").removeprefix("huggingface.co/"),
                }
            )
        return rows


def local_models(agent, source, query, custom):
    label = LOCAL[source][0]
    restricted = None
    with httpx.Client(timeout=httpx.Timeout(4, connect=1.1), trust_env=False) as client:
        for base, key in connection_candidates(agent, source, custom).items():
            try:
                rows = server_rows(client, base, source, key)
                return {
                    "models": [
                        r for r in rows if query.casefold() in r["id"].casefold()
                    ],
                    "base": base,
                    "total": len(rows),
                }
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in {401, 403} and restricted is None:
                    restricted = base
            except (httpx.HTTPError, ValueError, OSError):
                continue
    if restricted:
        raise ValueError(
            f"{label} at {restricted} requires access. Check its API key in Agent Zero."
        )
    if custom:
        raise ValueError(f"Could not read the {label} catalog at the supplied URL.")
    raise ValueError(
        f"No running {label} server found. Start its local server and refresh, or enter its URL."
    )


def hub_items(client, source, query):
    # Allow pasted model-page links, family names, exact IDs and owner/prefix searches.
    query = re.sub(
        r"^https?://(?:www\.)?huggingface\.co/", "", query, flags=re.I
    ).strip("/")
    qualified = REPO.fullmatch(query)
    if qualified and (source != "unsloth" or query.lower().startswith("unsloth/")):
        exact = client.get(f"{HUB}/{query}")
        if exact.is_success:
            return [exact.json()]
        if exact.status_code not in {401, 403, 404}:
            exact.raise_for_status()

    params = {
        "sort": "downloads",
        "direction": -1,
        "limit": 64,
        "filter": "safetensors",
        "pipeline_tag": "text-generation",
    }
    if source == "unsloth":
        params["author"] = "unsloth"
        if qualified:
            query = query.split("/", 1)[1]
    if query:
        params["search"] = query
    reply = client.get(HUB, params=params)
    reply.raise_for_status()
    return reply.json()


def search(agent, p):
    source = p.get("source", "unsloth")
    query = str(p.get("query", "")).strip()[:180]
    if source in LOCAL:
        return local_models(agent, source, query, str(p.get("base", "")).strip())
    if source not in {"unsloth", "huggingface"}:
        raise ValueError("Choose a model source.")
    try:
        with httpx.Client(timeout=12, follow_redirects=True) as client:
            items = hub_items(client, source, query)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 429:
            raise ValueError(
                "Hugging Face is rate-limiting requests. Retry in a moment."
            ) from None
        raise ValueError(
            f"Hugging Face returned HTTP {exc.response.status_code}. Retry the search."
        ) from None
    except httpx.HTTPError:
        raise ValueError(
            "Agent Zero could not reach Hugging Face. Check its internet connection and retry."
        ) from None

    rows = []
    for m in items:
        identity = m["id"]
        tags = m.get("tags", [])
        names = {f.get("rfilename", "") for f in m.get("siblings", [])}
        if names:
            if "config.json" not in names or not any(
                re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", n) for n in names
            ):
                continue
        elif (
            m.get("library_name") in {"gguf", "mlx", "peft"}
            or "adapter" in tags
            or any(x in identity.lower() for x in ("-gguf", "-mlx"))
        ):
            continue
        rows.append(
            {
                "id": identity,
                "format": "Safetensors",
                "downloads": m.get("downloads", 0),
                "gated": bool(m.get("gated")),
            }
        )
        if len(rows) >= 32:
            break
    return {"models": rows}
