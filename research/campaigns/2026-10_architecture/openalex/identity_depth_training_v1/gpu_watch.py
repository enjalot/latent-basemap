"""Independent guard remains active while a native GPU call holds the GIL."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from common import write_json


def start_ticks(pid):
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]


def watch(pid, ticks, root, output):
    peak, started = 0, time.monotonic()
    while Path(f'/proc/{pid}').exists() and start_ticks(pid) == ticks:
        used = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True, timeout=10).strip()) * 2**20
        peak = max(peak, used)
        free = shutil.disk_usage(root).free
        failed = used > 30_000_000_000 or free < 150 * 2**30
        write_json(output, {'parent_pid': pid, 'parent_start_ticks': ticks, 'status': 'limit_exceeded' if failed else 'watching',
                            'peak_device_bytes': peak, 'free_disk_bytes': free, 'elapsed_seconds': time.monotonic() - started,
                            'sample_interval_seconds': 2})
        if failed:
            os.kill(pid, signal.SIGTERM)
            time.sleep(5)
            if Path(f'/proc/{pid}').exists() and start_ticks(pid) == ticks:
                os.kill(pid, signal.SIGKILL)
            return
        time.sleep(2)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pid', type=int, required=True)
    p.add_argument('--ticks', required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    watch(a.pid, a.ticks, a.root, a.output)
