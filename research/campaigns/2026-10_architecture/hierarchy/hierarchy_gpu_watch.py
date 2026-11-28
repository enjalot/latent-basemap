import argparse
import os
from pathlib import Path
import signal
import shutil
import subprocess
import time
from hierarchy_common import process_identity, write, now, H, read


def run(a):
    peak = 0
    while (identity := process_identity(a.pid)) and identity['start_ticks'] == a.ticks and identity['state'] != 'Z':
        used = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                                          text=True, timeout=10).strip()) * 2**20
        peak = max(peak, used)
        free = {p: shutil.disk_usage(p).free for p in ['/data', '/data2']}
        failed = used > 30000000000 or min(free.values()) < 150 * 2**30
        failed = failed or time.time() >= read(H / 'contract.json')['deadline_timestamp']
        write(a.output, {'status': 'limit_exceeded' if failed else 'watching', 'utc': now(),
                        'parent_pid': a.pid, 'parent_start_ticks': a.ticks,
                        'peak_device_bytes': peak, 'free_bytes': free, 'sample_interval_seconds': 2})
        if failed:
            os.kill(a.pid, signal.SIGTERM)
            time.sleep(5)
            identity = process_identity(a.pid)
            if identity and identity['start_ticks'] == a.ticks and identity['state'] != 'Z':
                os.kill(a.pid, signal.SIGKILL)
            return
        time.sleep(2)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--pid', type=int, required=True)
    p.add_argument('--ticks', required=True); p.add_argument('--output', type=Path, required=True)
    run(p.parse_args())
