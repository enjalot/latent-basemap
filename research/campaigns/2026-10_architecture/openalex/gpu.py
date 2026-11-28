"""Shared workstation GPU locks and per-task status; no existing owner edits."""
from contextlib import ExitStack
from datetime import datetime, timezone, timedelta
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import ROOT, disk_guard, write_json

COORDINATION = Path("/home/enjalot/code/latent-labs/coordination")
OWN = COORDINATION / "gpu-openalex.json"
LOCKS = [Path("/data/latent-basemap/sandbox/.gpu.lock"), Path("/data/latent-basemap/.gpu_lease")]


class GpuLease:
    def __init__(self, job, root=ROOT):
        self.job, self.root = job, root
        self.stack = ExitStack()
        self.peak_bytes = 0
        self.last_check = 0
        self.watchdog = None

    def status(self, active, note=""):
        write_json(OWN, {"agent": "openalex", "updated": datetime.now(timezone.utc).isoformat(),
                        "current": [{"job_id": self.job, "pid": os.getpid(), "desc": self.job,
                                     "gpu_profile": "saturating", "vram_gb": 30,
                                     "preemptible": False}] if active else [],
                        "pending": [], "requests": [], "responses": [],
                        "notes": note})

    def __enter__(self):
        try:
            for path in LOCKS:
                handle = self.stack.enter_context(path.open("a"))
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for path in COORDINATION.glob("gpu-*.json"):
                if path == OWN:
                    continue
                saved = json.loads(path.read_text())
                if any(job.get("pid") and Path("/proc", str(job["pid"])).exists()
                       for job in saved.get("current", [])):
                    raise RuntimeError(f"Another live GPU coordination claim: {path.name}")
                now = datetime.now(timezone.utc)
                updated = datetime.fromisoformat(saved["updated"].replace("Z", "+00:00"))
                if now - updated <= timedelta(minutes=45):
                    for job in saved.get("pending", []):
                        earliest = job.get("earliest_start")
                        if not earliest or datetime.fromisoformat(earliest.replace("Z", "+00:00")) <= now + timedelta(minutes=20):
                            raise RuntimeError(f"Another pending GPU reservation: {path.name}")
            apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
            if apps.strip():
                raise RuntimeError("GPU has another compute process despite free locks")
            disk_guard(self.root)
            self.status(True, "New user-authorized OpenAlex task; both shared GPU locks held; old campaigns stay closed")
            from gpu_watch import start_ticks
            self.watch_path = self.root / 'resource-watches' / f'{self.job}-{os.getpid()}.json'
            self.watchdog = subprocess.Popen([sys.executable, str(Path(__file__).with_name('gpu_watch.py')),
                                             '--pid', str(os.getpid()), '--ticks', start_ticks(os.getpid()),
                                             '--root', str(self.root), '--output', str(self.watch_path)],
                                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
            return self
        except BaseException:
            self.stack.close()
            raise

    def check(self, force=False):
        if not force and time.monotonic() - self.last_check < 10:
            return
        used = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip()) * 2**20
        self.peak_bytes = max(self.peak_bytes, used)
        if used > 30_000_000_000:
            raise RuntimeError("Whole-device 30 GB GPU envelope exceeded")
        disk_guard(self.root)
        self.status(True, f"Both shared locks held; observed whole-device peak {self.peak_bytes} bytes")
        self.last_check = time.monotonic()

    def __exit__(self, exc_type, exc, tb):
        if self.watchdog:
            self.watchdog.terminate()
            self.watchdog.wait(timeout=10)
            if self.watch_path.exists():
                saved = json.loads(self.watch_path.read_text())
                self.peak_bytes = max(self.peak_bytes, saved['peak_device_bytes'])
                if saved['status'] != 'limit_exceeded':
                    saved['status'] = 'closed'
                    write_json(self.watch_path, saved)
        self.status(False, f"{self.job} {'failed: ' + exc_type.__name__ if exc_type else 'finished'}; observed peak {self.peak_bytes} bytes")
        self.stack.close()
