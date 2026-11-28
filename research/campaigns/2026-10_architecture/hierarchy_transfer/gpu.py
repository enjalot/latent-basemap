"""Use both existing shared leases and the workstation ownership protocol."""
from contextlib import ExitStack
from datetime import datetime, timezone, timedelta
import fcntl
import os
from pathlib import Path
import subprocess
import time
from common import now, read, write, guard, identity

COORD = Path('/home/enjalot/code/latent-labs/coordination')
OWN = COORD / 'gpu-hierarchy-transfer.json'


class Lease:
    def __init__(self, name): self.name = name; self.stack = ExitStack(); self.last = 0; self.claimed = False

    def status(self, active):
        write(OWN, {'agent': 'hierarchy-transfer', 'updated': now(),
            'current': [{'job_id': self.name, 'pid': os.getpid(), 'gpu_profile': 'saturating',
                'vram_gb': 28, 'preemptible': False}] if active else [],
            'pending': [], 'requests': [], 'responses': [],
            'notes': 'New owner-authorized24hour campaign; prior campaign closed. Both shared GPU leases held while active.'})

    def __enter__(self):
        try:
            guard()
            for p in ['/data/latent-basemap/sandbox/.gpu.lock', '/data/latent-basemap/.gpu_lease']:
                f = self.stack.enter_context(open(p, 'a')); fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for p in COORD.glob('gpu-*.json'):
                if p == OWN: continue
                x = read(p)
                for job in x.get('current', []):
                    owner = identity(job.get('pid', -1))
                    assert not owner or owner['state'] == 'Z', f'LiveGPUowner:{p.name}'
                stamp = datetime.fromisoformat(x['updated'].replace('Z', '+00:00'))
                if datetime.now(timezone.utc)-stamp < timedelta(minutes=45):
                    for job in x.get('pending', []):
                        earliest = job.get('earliest_start')
                        assert earliest and datetime.fromisoformat(earliest.replace('Z', '+00:00')) > datetime.now(timezone.utc)+timedelta(hours=1), f'PendingGPUowner:{p.name}'
            apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=10)
            assert all(int(pid.strip()) == os.getpid() for pid in apps.splitlines() if pid.strip()), 'unclaimed GPU compute process'
            self.status(True); self.claimed = True; return self
        except BaseException:
            self.stack.close(); raise

    def check(self):
        guard()
        if time.monotonic()-self.last > 30:
            self.status(True); self.last = time.monotonic()

    def __exit__(self, *_):
        if self.claimed: self.status(False)
        self.stack.close()
