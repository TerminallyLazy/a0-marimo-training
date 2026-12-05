"""Entrypoint inside the private Agent Zero notebook guest."""

import json
import os
import secrets
import socket
import subprocess
import sys
from pathlib import Path

version = "0.26.1"
home = Path("/var/lib/marimo-training")
home.mkdir(parents=True, exist_ok=True)
os.chdir("/data")
Path("notebooks").mkdir(exist_ok=True)
if not (home / version).exists():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-cache-dir",
            "marimo==" + version,
        ],
        check=True,
    )
    (home / version).touch()
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
token = secrets.token_urlsafe(40)
(home / "token").write_text(token)
(home / "token").chmod(0o600)
temp = home / "server.tmp"
temp.write_text(json.dumps({"url": f"http://127.0.0.1:{port}", "token": token}))
temp.replace(home / "server.json")
# The editor banner includes its access token. Keep it out of service logs.
with open(os.devnull, "w") as private:
    os.dup2(private.fileno(), sys.stdout.fileno())
    os.dup2(private.fileno(), sys.stderr.fileno())
os.execv(
    sys.executable,
    [
        sys.executable,
        "-m",
        "marimo",
        "edit",
        "notebooks",
        "--headless",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--token-password-file",
        str(home / "token"),
    ],
)
