"""Both shared GPU leases and an independent whole-device watchdog."""
from contextlib import ExitStack
from datetime import datetime, timezone, timedelta
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from hierarchy_common import H, read, write, now, guard, process_identity

COORD = Path('/home/enjalot/code/latent-labs/coordination')
OWN = COORD / 'gpu-openalex.json'


class Lease:
    def __init__(self, name):
        self.name = name
        self.stack = ExitStack()
        self.watcher = None
        self.last = 0
        self.peak = 0
        self.claimed = False

    def status(self, active, note):
        write(OWN, {'agent': 'openalex', 'updated': now(),
                   'current': [{'job_id': self.name, 'pid': os.getpid(), 'desc': self.name,
                                'gpu_profile': 'saturating', 'vram_gb': 30,
                                'preemptible': False}] if active else [],
                   'pending': [], 'requests': [], 'responses': [], 'notes': note})

    def __enter__(self):
        try:
            for p in [Path('/data/latent-basemap/sandbox/.gpu.lock'), Path('/data/latent-basemap/.gpu_lease')]:
                f = self.stack.enter_context(p.open('a'))
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for p in COORD.glob('gpu-*.json'):
                if p == OWN:
                    continue
                x = read(p)
                for job in x.get('current', []):
                    pid = job.get('pid')
                    if pid and (identity := process_identity(pid)) and identity['state'] != 'Z':
                        raise RuntimeError(f'Live GPU owner: {p.name}')
                updated = datetime.fromisoformat(x['updated'].replace('Z', '+00:00'))
                if datetime.now(timezone.utc) - updated < timedelta(minutes=45):
                    for job in x.get('pending', []):
                        earliest = job.get('earliest_start')
                        if not earliest or datetime.fromisoformat(earliest.replace('Z', '+00:00')) <= datetime.now(timezone.utc) + timedelta(minutes=30):
                            raise RuntimeError(f'Pending GPU owner: {p.name}')
            active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True)
            assert not active.strip(), 'Unclaimed compute process on GPU'
            guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))
            self.status(True, 'Owner-authorized 12-hour OpenAlex/MONET hierarchy campaign; both leases held.')
            self.claimed = True
            directory = H / 'resource-watches'; directory.mkdir(exist_ok=True)
            self.path = directory / f'{self.name}-{os.getpid()}.json'
            identity = process_identity(os.getpid())
            self.watcher = subprocess.Popen([sys.executable, str(Path(__file__).with_name('hierarchy_gpu_watch.py')),
                '--pid', str(os.getpid()), '--ticks', identity['start_ticks'], '--output', str(self.path)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return self
        except BaseException:
            if self.claimed:
                self.status(False, f'{self.name} failed during GPU admission; leases released.')
            self.stack.close()
            raise

    def check(self):
        guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))
        if time.monotonic() - self.last < 5:
            return
        used = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip()) * 2**20
        self.peak = max(self.peak, used)
        assert used <= 30000000000, 'GPU allocation cap'
        self.status(True, f'Hierarchy campaign; both leases held; sampled peak {self.peak} bytes.')
        self.last = time.monotonic()

    def __exit__(self, kind, error, tb):
        try:
            if self.watcher:
                self.watcher.terminate()
                self.watcher.wait(timeout=10)
                if self.path.exists():
                    x = read(self.path); self.peak = max(self.peak, x['peak_device_bytes'])
                    if x['status'] != 'limit_exceeded':
                        x['status'] = 'closed'; write(self.path, x)
        finally:
            self.status(False, f'{self.name} {"failed" if kind else "finished"}; sampled peak {self.peak} bytes.')
            self.stack.close()
