"""Smoke-test an installed Anatomica (from a wheel, outside the source tree).

    python scripts/smoke_installed.py            # uses the `anatomica` on PATH / in this venv

Checks the CLI, a fixture experiment + reproduction, the bundled example suites, and that
`anatomica serve` serves the bundled UI and API. Uses only the standard library and the fixture
model, so it needs no downloads.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

FIXTURE = {
    "name": "installed smoke", "kind": "patching", "model": "fixture-tiny", "hook": "resid_pre",
    "clean_prompt": "the capital of France is", "corrupt_prompt": "the capital of Italy is",
    "target": "Paris", "alternative": "Rome",
}


def exe() -> str:
    here = Path(sys.executable).parent
    for name in ("anatomica.exe", "anatomica"):
        if (here / name).exists():
            return str(here / name)
    found = shutil.which("anatomica")
    if not found:
        sys.exit("anatomica executable not found")
    return found


def run(*args: str, home: Path) -> str:
    out = subprocess.run([exe(), "--home", str(home), *args], capture_output=True, text=True, timeout=600)
    if out.returncode != 0:
        sys.exit(f"anatomica {' '.join(args)} failed ({out.returncode}):\n{out.stderr[-2000:]}")
    return out.stdout


def get(url: str) -> tuple[int, bytes]:
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, r.read()


def main() -> None:
    import anatomica

    pkg = Path(anatomica.__file__).resolve().parent
    assert "site-packages" in str(pkg), f"expected an installed package, got {pkg}"
    assert (pkg / "_web" / "index.html").exists(), "UI is not bundled in the package"
    print(f"package: {pkg}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        home = tmp / "home"
        print(run("--version", home=home).strip() or "version ok")
        assert "gpt2-small" in run("models", home=home)

        cfg = tmp / "fixture.json"
        cfg.write_text(json.dumps(FIXTURE), encoding="utf-8")
        report = json.loads(run("run", str(cfg), "--out", str(tmp / "bundle"), "-q", home=home))
        assert report["provenance_complete"] is True, report
        repro = json.loads(run("reproduce", str(tmp / "bundle"), "-q", home=home))
        assert repro["status"] == "reproduced", repro
        print(f"run + reproduce: {repro['status']}")

        suite = pkg / "_examples" / "suites" / "fixture_sanity.json"
        result = json.loads(run("suite", str(suite), home=home))
        assert result["n_ok"] == result["n_cases"] == 5, result
        print(f"bundled suite: {result['n_ok']}/{result['n_cases']} ok")

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        server = subprocess.Popen([exe(), "--home", str(home), "serve", "--port", str(port)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            base = f"http://127.0.0.1:{port}"
            for _ in range(240):
                try:
                    if get(base + "/health")[0] == 200:
                        break
                except OSError:
                    time.sleep(0.5)
            else:
                sys.exit("server did not start")
            status, html = get(base + "/")
            assert status == 200 and b"<div id=\"root\">" in html, html[:200]
            examples = json.loads(get(base + "/suites/examples")[1])["examples"]
            assert {"fixture_sanity.json", "gpt2_capitals.json"} <= {e["file"] for e in examples}
            print(f"serve: UI and API ok on {base}")
        finally:
            # On Windows the console-script .exe is a launcher with the real server as its child,
            # so stop the whole tree (psutil is a runtime dependency).
            import psutil

            procs = [psutil.Process(server.pid), *psutil.Process(server.pid).children(recursive=True)]
            for p in procs:
                try:
                    p.kill()
                except psutil.NoSuchProcess:
                    pass
            psutil.wait_procs(procs, timeout=20)
    print("installed smoke test passed")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    main()
