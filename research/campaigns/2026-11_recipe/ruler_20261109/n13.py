"""MONET 104M world, N13: prepare the R2 publication. DRY RUN: lists files and sizes, uploads nothing, touches no bucket,
no credentials, nothing in latent-craft.

  python n13.py     writes n/monet-104m/r2-dryrun.json and r2-filelist.tsv (key, local path, bytes)

Checks: every file under 1 GB (a file over it gets a planned split into parts); the bundles' thumbnail rows (global rows in
clusters/<id>.bin -> (prov_shard_idx, prov_local_row)) all exist in the live 128px store's manifest
(https://assets.latent.download/monet/thumbs/full-128-20260908a/manifest.json: per shard [rows, bytes]), and the manifest's
per-shard row counts equal the 256px store's (the bundles' refs) for all 10,880 shards.
"""
import json, os, sys, time, urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
N = Path('/data2/latent-basemap-research/ruler-20261109/n/monet-104m'); HL = Path('/data2/hunt-lab/cluster'); AUX = HL / 'proto-aux'
WORLDS = ('world-monet-104m-leaf18', 'world-monet-104m-leaf20')
MANIFEST = 'https://assets.latent.download/monet/thumbs/full-128-20260908a/manifest.json'
THUMBS = Path('/data2/monet/pool-20m-thumbs256/shards'); GB = 10 ** 9; LIMIT = 1 << 30


def files_under(root, key_prefix, seen):
    out = []
    for dp, dn, fn in os.walk(root, followlinks=True):
        for f in fn:
            p = Path(dp) / f; real = p.resolve(); key = key_prefix + str(p.relative_to(root))
            out.append(dict(key=key, path=str(p), real=str(real), bytes=real.stat().st_size, duplicate_of=seen.get(str(real))))
            seen.setdefault(str(real), key)
    return out


def main():
    t = time.monotonic(); seen = {}; groups = {}
    for w in WORLDS:
        groups[f'bundle {w}'] = files_under(HL / w, f'monet/worlds/{w}/', seen)
        for sub, pre in ((AUX / w, f'monet/proto-aux/{w}/'), (AUX / 'shapes' / w, f'monet/proto-aux/shapes/{w}/'), (AUX / 'faces' / w, f'monet/proto-aux/faces/{w}/'), (AUX / 'map' / w, f'monet/proto-aux/map/{w}/')):
            if sub.exists():
                groups.setdefault(f'sidecars {w}', []).extend(files_under(sub, pre, seen))
    groups['lookup (pq64 client, 2^20)'] = files_under(N / 'client-k20', 'monet/lookup/monet-104m-k20/', seen)
    groups['original URLs, complement (new)'] = files_under(Path('/data2/monet/pool-complement-urls/shards'), 'monet/urls/complement-20261119/', seen)
    groups['original URLs, pool (published already per the plan; listed for completeness)'] = files_under(Path('/data2/monet/pool-20m-urls/shards'), 'monet/urls/pool-20260904/', seen)
    rows = []; summary = {}
    for g, fs in groups.items():
        fs = [f for f in fs if not f['key'].endswith(('.done', '.tmp'))]
        new = [f for f in fs if f['duplicate_of'] is None]; big = [f for f in new if f['bytes'] >= LIMIT]
        for f in big:  # planned split: parts of at most 512 MiB, keys <key>.partNN
            f['split'] = dict(parts=int(np.ceil(f['bytes'] / (1 << 29))), part_bytes=1 << 29, note='range-readable parts; the client reads rows by part')
        summary[g] = dict(files=len(new), bytes=int(sum(f['bytes'] for f in new)), gb=round(sum(f['bytes'] for f in new) / GB, 3), duplicates_skipped=len(fs) - len(new), over_1gib=[dict(key=f['key'], bytes=f['bytes'], split=f['split']) for f in big],
                          largest=max((f['bytes'] for f in new), default=0))
        rows += new
    new_required = sum(v['bytes'] for k, v in summary.items() if 'published already' not in k)
    # thumbnail check against the live 128px manifest
    req = urllib.request.Request(MANIFEST, headers={'User-Agent': 'Mozilla/5.0 (compatible; generic-client/1.0)'})
    with urllib.request.urlopen(req, timeout=60) as r:
        man = json.loads(r.read())
    m_rows = np.array([s[0] for s in man['shards']], np.int64); assert len(m_rows) == 10880 and man['rows'] == int(m_rows.sum())
    s256 = np.array([json.loads((THUMBS / f'{i:04d}.meta.json').read_text())['n_rows'] for i in range(10880)], np.int64)
    from experiments.ruler_20261109 import n1
    sh, lr = n1.global_prov(); thumbs = {}
    for w in WORLDS:
        top = json.loads((HL / w / 'top.json').read_text()); seen_rows = 0; bad = 0; shards = set()
        for c in top['clusters']:
            sw = json.loads((HL / c['subworld'] / 'top.json').read_text()) if c.get('subworld') else None
            for x in (sw['clusters'] if sw else [c]):
                base = HL / (c['subworld'] if sw else w); n = json.loads((base / x['interior']['meta']).read_text())['count']
                r_ = np.fromfile(base / x['interior']['bin'], dtype='<u4', count=n).astype(np.int64); s_ = sh[r_]; l_ = lr[r_]
                bad += int((l_ >= m_rows[s_]).sum()); seen_rows += n; shards |= set(np.unique(s_).tolist())
        thumbs[w] = dict(rows_checked=seen_rows, rows_outside_128_manifest=bad, shards_used=len(shards))
    rec = dict(dry_run=True, uploaded=False, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), groups=summary,
               new_required_bytes=int(new_required), new_required_gb=round(new_required / GB, 2), plan_estimate_new_gb=11,
               every_file_under_1gib_after_splits=all(f['bytes'] < LIMIT or 'split' in f for f in rows),
               thumbs128=dict(manifest=MANIFEST, rows=int(man['rows']), shards=len(m_rows), shard_rows_equal_256_store=int((m_rows == s256).sum()), per_world=thumbs),
               seconds=time.monotonic() - t, note='nothing uploaded; key prefixes are a proposal for the latent-craft bucket at assets.latent.download')
    (N / 'r2-dryrun.json').write_text(json.dumps(rec, indent=1))
    with open(N / 'r2-filelist.tsv', 'w') as f:
        f.write('key\tlocal_path\tbytes\tsplit_parts\n')
        for x in rows:
            f.write(f"{x['key']}\t{x['real']}\t{x['bytes']}\t{x.get('split', {}).get('parts', 1)}\n")
    print(json.dumps({k: rec[k] for k in ('new_required_gb', 'plan_estimate_new_gb', 'every_file_under_1gib_after_splits', 'thumbs128')}, indent=1))


if __name__ == '__main__':
    main()
