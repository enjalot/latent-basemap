"""Downloader safety guard for verified, reconstructible staging eviction.

The root cleanup operator alone creates monet-staging-eviction.json AFTER exact
CLIP/LIGHT verification and removal. This module never removes any file.
"""
import hashlib, json, os, stat
from pathlib import Path

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def completed_eviction(out):
    receipt = Path(out) / 'monet-staging-eviction.json'
    if not receipt.exists():
        return False
    require(receipt.is_file() and (not receipt.is_symlink()), 'Monet staging safety validation failed')
    r = json.loads(receipt.read_text())
    require(r['PASS'] is True and r['schema'] == 'monet-staging-eviction-v1' and (r['root'] == str(out)), 'Monet staging safety validation failed')
    for key in ('clip_verification', 'light_verification'):
        b = r[key]
        p = Path(b['path'])
        require(p.is_file() and (not p.is_symlink()) and (sha(p) == b['sha256']), 'Monet staging safety validation failed')
        require(json.loads(p.read_text())['PASS'] is True, 'Monet staging safety validation failed')
    require(r['retained_files'] and r['metadata'], 'Monet staging safety validation failed')
    require(str(Path(out) / 'clip512.f32.npy') in r['retained_files'], 'Monet staging safety validation failed')
    for name in ('manifest.json', 'validity.json', 'full_shards.json', 'done_shards.json', 'offsets.npy'):
        require(str(Path(out) / name) in r['metadata'], 'Monet staging safety validation failed')
    for name, expected in r['retained_files'].items():
        p = Path(name)
        require(p.parent == Path(out), 'Monet staging safety validation failed')
        s = p.lstat()
        require(stat.S_ISREG(s.st_mode), 'Monet staging safety validation failed')
        require({k: getattr(s, 'st_' + k) for k in ('dev', 'ino', 'size', 'mtime_ns', 'ctime_ns')} == expected, 'Monet staging safety validation failed')
    for name, expected in r['metadata'].items():
        p = Path(name)
        require(p.parent == Path(out) and p.is_file() and (not p.is_symlink()), 'Monet staging safety validation failed')
        require(sha(p) == expected, 'Monet staging safety validation failed')
    for name in ('clip', 'light'):
        p = Path(out) / name
        require(not p.is_symlink(), 'Monet staging safety validation failed')
        require(not p.exists() or (p.is_dir() and (not any(p.iterdir()))), 'Monet staging safety validation failed')
    print('[complement] Verified completed staging eviction; consolidated dataset retained. No download/finalize performed.', flush=True)
    return True

def require_staging(out, n_pool, count):
    for folder, suffix in (('clip', '.f32.npy'), ('light', '.npz')):
        directory = Path(out) / folder
        require(directory.is_dir() and (not directory.is_symlink()), 'Staging missing; use explicit reconstruction, never finalize.')
        for gi in range(n_pool, n_pool + count):
            p = directory / f'{gi:05d}{suffix}'
            require(p.is_file() and (not p.is_symlink()), f'Missing staging {p}; refusing to overwrite consolidated data.')
