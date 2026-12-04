"""Paths, downloads and run records."""

import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
REPORTS = ROOT / "reports"
RUNS = REPORTS / "runs"
FIGURES = REPORTS / "figures"

# The full training pool; smaller samples come from the same rows.
POOL_ROWS = 10_000_000


def load_env() -> None:
    """Read TABPFN_TOKEN from .env."""
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "TABPFN_TOKEN" and value.strip():
                os.environ.setdefault("TABPFN_TOKEN", value.strip().strip("\"'"))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def download(url: str, dest: Path) -> Path:
    """Download once, using a temporary file until complete."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    log(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "tabpfn-scale-study/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        shutil.copyfileobj(r, f)
    if total and tmp.stat().st_size != total:
        raise IOError(f"incomplete download of {url}: {tmp.stat().st_size} of {total} bytes")
    tmp.rename(dest)
    return dest


def hardware() -> dict:
    """Record the client CPU, RAM and software versions."""
    import psutil

    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        try:
            cpu = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True, timeout=10, stderr=subprocess.DEVNULL,
            ).strip() or cpu
        except (OSError, subprocess.SubprocessError):
            pass
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return {
        "os": platform.platform(terse=True),
        "cpu": cpu,
        "cores": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30),
        "python": platform.python_version(),
    }


def hardware_label(hw: dict) -> str:
    return f"{hw['cpu']} ({hw['cores']} cores, {hw['ram_gb']} GB RAM)"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
