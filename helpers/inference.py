from hashlib import sha256
from urllib.parse import urlsplit

import httpx
from helpers import secrets


def credential(base):
    return (
        "MARIMO_INFERENCE_" + sha256(base.rstrip("/").encode()).hexdigest()[:32].upper()
    )


def validate_base(base):
    parts = urlsplit(base)
    if (
        not parts.hostname
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
        or parts.scheme not in {"http", "https"}
    ):
        raise ValueError("Enter an OpenAI-compatible endpoint ending in /v1.")
    if parts.scheme == "http" and parts.hostname not in {
        "127.0.0.1",
        "localhost",
        "::1",
        "host.docker.internal",
    }:
        raise ValueError("Use HTTPS for a network inference endpoint.")


def models_at(base, key):
    validate_base(base)
    with httpx.Client(timeout=15, trust_env=False, follow_redirects=False) as client:
        response = client.get(
            base.rstrip("/") + "/models",
            headers={"Authorization": "Bearer " + key} if key else {},
        )
        if response.status_code != 200:
            raise ValueError(
                "Inference endpoint returned HTTP " + str(response.status_code)
            )
        return [
            r["id"] for r in response.json()["data"] if isinstance(r.get("id"), str)
        ]


def runtime_key(base):
    return (
        secrets.get_default_secrets_manager()
        .load_secrets()
        .get(credential(base), "local-no-key")
    )


def post_inference(base, key, route, body):
    validate_base(base)
    with httpx.Client(timeout=120, trust_env=False, follow_redirects=False) as client:
        response = client.post(
            base.rstrip("/") + "/" + route,
            json=body,
            headers={"Authorization": "Bearer " + key} if key else {},
        )
        if response.status_code != 200:
            raise ValueError(
                f"Inference server returned HTTP {response.status_code} for {route}."
            )
        return response.json()
