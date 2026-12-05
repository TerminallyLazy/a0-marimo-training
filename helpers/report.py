import json
import shutil
import tempfile
from pathlib import Path

from helpers.sandbox import get_manager
from usr.plugins.marimo_training.helpers.local import open_local
from hashlib import sha256


def make_report(workspace, row, offline):
    open_local(workspace.scope, workspace.data / "workspace")
    manager = get_manager()
    name = "service-marimo-" + sha256(workspace.scope.encode()).hexdigest()[:16]
    rows = []
    for batch in workspace.db.execute(
        "SELECT data FROM events WHERE run=? ORDER BY cursor", (row["id"],)
    ):
        for e in json.loads(batch[0]):
            rows.append({k: v for k, v in e.items() if isinstance(v, (int, float))})
    target = workspace.data / "reports"
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=workspace.data / "workspace") as temp:
        stage = Path(temp)
        # TemporaryDirectory is private by default. Grant the managed guest access via the manager's mount ACL.
        stage.chmod(0o770)
        code = """import marimo
app = marimo.App()
@app.cell
def _():
    import marimo as mo
    return (mo,)
@app.cell
def _(mo):
    samples = SAMPLES
    step = mo.ui.slider(0, max(1,len(samples)-1), value=0, label="Sample", show_value=True)
    mo.vstack([mo.md("# Training report"),step])
    return samples, step
@app.cell
def _(mo,samples,step):
    mo.ui.table([samples[min(step.value,len(samples)-1)]] if samples else [])
    return
if __name__ == "__main__":
    app.run()
"""
        (stage / "report.py").write_text(code.replace("SAMPLES", repr(rows)))
        work = "/data/" + stage.name
        setup = manager.exec(
            name,
            [
                "python",
                "-c",
                "import shutil, subprocess, sys; shutil.which('uv') or subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'uv==0.13.13'])",
            ],
            timeout=900,
        )
        if setup.exit_code:
            raise ValueError("Could not install the WASM export dependency uv.")
        # marimo bounds dependency discovery to 120s. Cache its pinned Ruff tool before entering that timeout.
        warm = manager.exec(
            name,
            [
                "uv",
                "--no-progress",
                "tool",
                "run",
                "--from",
                "ruff==0.15.18",
                "--python",
                "/usr/local/bin/python",
                "--no-python-downloads",
                "ruff",
                "--version",
            ],
            timeout=900,
        )
        if warm.exit_code:
            raise ValueError("Could not prepare the WASM import analyzer.")
        command = (
            ["python", "/plugin/offline_report.py", work + "/report.py", work + "/site"]
            if offline
            else [
                "python",
                "-m",
                "marimo",
                "export",
                "html-wasm",
                work + "/report.py",
                "-o",
                work + "/site",
                "--mode",
                "run",
            ]
        )
        result = manager.exec(name, command, timeout=900)
        if result.exit_code or not (stage / "site/index.html").is_file():
            raise ValueError("WASM export failed: " + result.stderr[-500:])
        filename = row["id"] + ("-offline.zip" if offline else ".zip")
        with tempfile.TemporaryDirectory(dir=target) as output:
            archive = shutil.make_archive(
                str(Path(output) / "report"), "zip", stage / "site"
            )
            Path(archive).replace(target / filename)
    return {"file": filename}
