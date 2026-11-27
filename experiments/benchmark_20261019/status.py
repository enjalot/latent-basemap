"""Publish factual campaign status from durable job and review receipts."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from .scheduler import ROOT, read, write, alive, disk_used


def snapshot(root=ROOT):
    contract = read(root / 'campaign.json')
    jobs = []
    for path in sorted((root / 'jobs').glob('*/state.json')):
        state = read(path)
        receipt_path = path.parent / 'receipt.json'
        receipt = read(receipt_path) if receipt_path.exists() else {}
        status = state['status']
        if status == 'running' and not (alive(state['controller']) or alive(state.get('child', {}))):
            status = 'interrupted'
        jobs.append({'id': state['id'], 'status': status, 'gpu': state['spec']['gpu'],
                     'threads': state['spec']['threads'], 'memory_gib': state['spec']['memory_gib'],
                     'wall_seconds': receipt.get('wall_seconds', state.get('elapsed_seconds', 0)),
                     'gpu_stage_seconds': receipt.get('gpu_stage_seconds',
                         state.get('elapsed_seconds', 0) if state['spec']['gpu'] else 0),
                     'reason': receipt.get('reason', state.get('reason')),
                     'updated_utc': state['updated_utc'],
                     'peak_sampled_rss_bytes': receipt.get('peak_sampled_rss_bytes'),
                     'peak_sampled_vram_bytes': receipt.get('peak_sampled_vram_bytes')})
    reviews_path = root / 'reviews.json'
    reviews = read(reviews_path) if reviews_path.exists() else {'cells': [], 'findings': []}
    return {'updated_utc': datetime.now(timezone.utc).isoformat(),
            'deadline_utc': contract['deadline_utc'], 'state': contract['state'],
            'resources': contract['resources'], 'job_counts': dict(Counter(j['status'] for j in jobs)),
            'gpu_stage_hours': sum(j['gpu_stage_seconds'] for j in jobs) / 3600,
            'disk_allocated_gib': disk_used(root) / 1024 ** 3,
            'conditions': contract['conditions'], 'matrix': contract['matrix'],
            'jobs': jobs, 'cells': reviews['cells'], 'findings': reviews['findings'],
            'test_status': reviews.get('test_status', 'sealed'),
            'quality_policy': 'Only reviewed results count as benchmark cells. 524,288-row runs are pilots; comparative claims require at least 2M training rows.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--publish', type=Path)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--interval', type=float, default=30)
    args = parser.parse_args()
    if not 5 <= args.interval <= 60:
        parser.error('interval must be between 5 and 60 seconds')
    while True:
        value = snapshot(args.root)
        write(args.root / 'status.json', value)
        if args.publish:
            args.publish.parent.mkdir(parents=True, exist_ok=True)
            write(args.publish, value)
        print(json.dumps({k: value[k] for k in ['updated_utc', 'job_counts', 'gpu_stage_hours', 'disk_allocated_gib']}), flush=True)
        deadline = datetime.fromisoformat(value['deadline_utc']).timestamp()
        if not args.watch or time.time() >= deadline or value['state'] in {'complete', 'closed'}:
            break
        time.sleep(min(args.interval, max(0, deadline - time.time())))


if __name__ == '__main__':
    main()
