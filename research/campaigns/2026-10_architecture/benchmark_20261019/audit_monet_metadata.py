"""Independently bind MONET identity columns and inspect validity sentinels."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .audit_roles import file_sha


def audit(output):
    started = time.monotonic()
    root = Path('/data/latent-basemap/sandbox/hierarchy-20261018/monet-identity-metadata-v1')
    summary_path = root / 'summary.json'
    summary = json.loads(summary_path.read_text())
    failures, files, arrays = [], [], {}
    expected_rows = 103_816_750
    if summary['status'] != 'complete' or summary['rows'] != expected_rows or summary['pool_boundary'] != 19_344_847:
        raise ValueError('MONET metadata source universe changed')
    for name, expected_sha in summary['files'].items():
        path = root / name
        digest = file_sha(path)
        if digest != expected_sha:
            failures.append(f'metadata file hash mismatch: {name}')
        arrays[name] = np.load(path, mmap_mode='r', allow_pickle=False)
        if arrays[name].shape != (expected_rows,):
            failures.append(f'metadata shape mismatch: {name}')
        files.append({'path': str(path), 'sha256': digest, 'shape': list(arrays[name].shape),
                      'dtype': str(arrays[name].dtype)})
    counts = dict(invalid_cluster=0, invalid_image_id=0, valid_zero_cluster=0,
                  valid_max_uint_cluster=0, invalid_source=0)
    for start in range(0, expected_rows, 1_000_000):
        stop = min(start + 1_000_000, expected_rows)
        cluster = arrays['cluster.u64.npy'][start:stop]
        valid = arrays['cluster-valid.bool.npy'][start:stop]
        counts['invalid_cluster'] += int((~valid).sum())
        counts['invalid_image_id'] += int((~arrays['id-valid.bool.npy'][start:stop]).sum())
        counts['valid_zero_cluster'] += int(((cluster == 0) & valid).sum())
        counts['valid_max_uint_cluster'] += int(((cluster == np.iinfo(np.uint64).max) & valid).sum())
        counts['invalid_source'] += int((arrays['source.u8.npy'][start:stop] >= len(summary['source_names'])).sum())
    if counts['invalid_cluster'] or counts['invalid_image_id'] or counts['invalid_source']:
        failures.append('metadata contains invalid rows; explicit handling required before allocation')
    result = {
        'schema': 'benchmark-manager-monet-metadata-audit-v1',
        'status': 'passed' if not failures else 'failed', 'failures': failures,
        'source_rows': expected_rows, 'pool_boundary': summary['pool_boundary'],
        'summary': {'path': str(summary_path), 'sha256': file_sha(summary_path)},
        'metadata_files': files, 'counts': counts,
        'family_policy': 'Preserve every valid uint64 cluster key, including numeric zero. Zero is not declared missing by the bound source metadata. Conservative shared-cluster exclusion applies to protected zero keys.',
        'image_identity_policy': 'Join the exact structured (uint16 prefix, uint64 value) pair; prefix alone is not an image identity.',
        'limits': 'Confirms integrity and validity of the prior full-source metadata conversion; does not independently rederive every string or prove every upstream embedding join.',
        'upstream_documentation': 'https://huggingface.co/datasets/jasperai/monet/blob/main/README.md',
        'sealed_access': 'Identity metadata only; no embeddings, captions, images, labels selected by test role, or outcomes.',
        'seconds': time.monotonic() - started,
    }
    Path(output).write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': result['status'], 'counts': counts, 'seconds': result['seconds']}))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    audit(parser.parse_args().output)
