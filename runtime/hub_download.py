"""Download and verify the Transformers files of one pinned Hub repository."""

import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler


class Redirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new and urlsplit(req.full_url).netloc != urlsplit(newurl).netloc:
            new.remove_header("Authorization")
        return new


def get(url):
    headers = {"User-Agent": "Agent-Zero-Model-Training/0.2"}
    token = os.environ.get("HF_TOKEN", "")
    if token:
        headers["Authorization"] = "Bearer " + token
    return build_opener(Redirect).open(Request(url, headers=headers), timeout=90)


def write(path, value):
    temp = path.with_suffix(".tmp-" + str(os.getpid()))
    temp.write_text(json.dumps(value))
    temp.replace(path)


def files_for(info):
    files = {
        x["rfilename"]: x
        for x in info["siblings"]
        if "/" not in x["rfilename"] and "\\" not in x["rfilename"]
    }
    if "config.json" not in files:
        raise ValueError(
            "This repository has no Transformers config. Choose its base training weights."
        )
    weights = [
        name
        for name in files
        if re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", name)
    ]
    if not weights:
        raise ValueError(
            "Choose a Transformers repository containing full Safetensors weights."
        )
    if "model.safetensors" in weights:
        weights = ["model.safetensors"]
    elif "model.safetensors.index.json" not in files:
        raise ValueError("The shard index is missing.")
    keep = {
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "tokenizer.model.v3",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "vocab.txt",
        "merges.txt",
        "spiece.model",
        "chat_template.jinja",
        "preprocessor_config.json",
        "processor_config.json",
    } | set(weights)
    if "model.safetensors" not in weights:
        keep.add("model.safetensors.index.json")
    return [file for name, file in files.items() if name in keep]


def download(folder, repo):
    state = folder / "download.json"

    def report(status, **extra):
        write(state, {"repo": repo, "pid": os.getpid(), "status": status, **extra})

    try:
        report("resolving")
        with get("https://huggingface.co/api/models/" + repo + "?blobs=true") as res:
            info = json.load(res)
        sha = info["sha"]
        if not re.fullmatch("[0-9a-f]{40,64}", sha):
            raise ValueError("Unknown Hub revision.")
        folder_model = folder / sha
        folder_model.mkdir(exist_ok=True)
        files = files_for(info)
        total = sum(f["size"] for f in files)
        done = 0
        remaining = sum(
            f["size"] for f in files if not (folder_model / f["rfilename"]).exists()
        )
        if shutil.disk_usage(folder).free < remaining:
            raise ValueError("The selected notebook has insufficient free disk space.")
        for f in files:
            path = folder_model / f["rfilename"]
            if path.is_file():
                # Only verified temporary files are renamed into this directory.
                done += path.stat().st_size
                continue
            part = path.with_suffix(path.suffix + ".part")
            expected = (f.get("lfs") or {}).get("sha256")
            digest = (
                hashlib.sha256()
                if expected
                else hashlib.sha1(b"blob " + str(f["size"]).encode() + b"\0")
            )
            received = 0
            last = 0
            with (
                get(
                    "https://huggingface.co/"
                    + repo
                    + "/resolve/"
                    + sha
                    + "/"
                    + quote(path.name)
                ) as response,
                part.open("wb") as out,
            ):
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
                    digest.update(chunk)
                    received += len(chunk)
                    if time.monotonic() - last > 0.7:
                        report(
                            "downloading",
                            done=done + received,
                            total=total,
                            file=path.name,
                        )
                        last = time.monotonic()
            if received != f["size"] or digest.hexdigest() != (
                expected or f.get("blobId")
            ):
                part.unlink(missing_ok=True)
                raise ValueError(
                    "The downloaded file failed verification: " + path.name
                )
            part.replace(path)
            done += received
        report("ready", done=done, total=total, path=str(folder_model), revision=sha)
    except Exception as exc:
        from urllib.error import HTTPError

        detail = (
            (
                "Hub returned HTTP "
                + str(exc.code)
                + ". Check repository access on the notebook."
            )
            if isinstance(exc, HTTPError)
            else str(exc)[:220]
        )
        report("failed", detail=detail)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with (folder / "download.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)
        download(folder, sys.argv[2])
