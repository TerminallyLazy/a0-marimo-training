"""Bundle the generated training report and its pinned WebAssembly dependencies."""

import asyncio
import hashlib
import json
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import marimo
from marimo._export.exporter import Exporter
from marimo._export.file import export_wasm
from marimo._export.requests import WASMFileExportRequest
from marimo._pyodide.pyodide_constraints import PYODIDE_VERSION
from marimo._schemas.export_options import WASMExportOptions, WASMRuntimeConfig
from marimo._utils.marimo_path import MarimoPath


def matches(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def export_report(notebook, output):
    # Only the built-in report uses this dependency lock. Its cells import marimo.
    runtime = json.loads(Path(__file__).with_name("report-runtime.json").read_text())
    if (runtime["marimo"], runtime["pyodide"]) != (marimo.__version__, PYODIDE_VERSION):
        raise ValueError(
            "The offline report runtime does not match the installed marimo version."
        )
    cache = Path("/var/lib/marimo-training/wasm")
    cache.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)

    def bundle(item):
        relative, source = item
        digest = source["sha256"]
        cached = cache / digest
        if not matches(cached, digest):
            with tempfile.TemporaryDirectory(dir=cache) as directory:
                download = Path(directory) / "download"
                with (
                    urlopen(source["url"], timeout=120) as response,
                    download.open("wb") as stream,
                ):
                    shutil.copyfileobj(response, stream)
                if not matches(download, digest):
                    raise ValueError(f"Checksum mismatch for {relative}.")
                download.replace(cached)
        dest = output / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, dest)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(bundle, runtime["assets"].items()))
    (output / "packages/index").mkdir(exist_ok=True)
    (output / "pyodide/pyodide-lock.json").write_text(json.dumps(runtime["lockfile"]))
    Exporter().export_assets(output)
    options = WASMExportOptions(
        mode="run",
        show_code=False,
        runtime=WASMRuntimeConfig(
            pyodide_index_url="./pyodide/",
            pyodide_lockfile_url="./pyodide/pyodide-lock.json",
            pypi_index_url="./packages/index/",
        ),
    )
    result = asyncio.run(
        export_wasm(
            WASMFileExportRequest(path=MarimoPath(str(notebook)), options=options)
        )
    )
    if result.did_error:
        raise ValueError("marimo could not render the training report.")
    (output / "index.html").write_bytes(result.bytez)


if __name__ == "__main__":
    export_report(Path(sys.argv[1]), Path(sys.argv[2]))
