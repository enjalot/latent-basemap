"""Observe a supervisor child without treating its exit transition as a live job."""
from pathlib import Path
import time

from campaign_priority import identity


def active_primary_child(child, expected_code):
    if child['returncode'] is not None:
        return None
    expected_code = str(Path(expected_code))
    for _ in range(20):
        first = identity(child['pid'])
        if first is None or first['state'] == 'Z':
            return None
        # /proc/stat and /proc/cmdline are separate reads. Exiting children can
        # lose their command line before the next stat read observes state Z.
        if not first['argv']:
            time.sleep(.01)
            continue
        second = identity(child['pid'])
        if second is None or second['state'] == 'Z':
            return None
        if first['start_ticks'] != second['start_ticks']:
            raise ValueError('Primary child PID generation changed')
        if not second['argv']:
            time.sleep(.01)
            continue
        if not any(expected_code in arg for arg in second['argv']):
            raise ValueError('Unexpected live primary child command')
        return second
    raise RuntimeError('Could not obtain a stable live-child observation; do not admit GPU work')
