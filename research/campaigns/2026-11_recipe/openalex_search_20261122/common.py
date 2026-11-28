"""Shared paths and helpers for the OpenAlex search-map plan (latent-labs/guides/plan-openalex-search-map-20261122.md)."""
import json, os, resource, sys, time
from pathlib import Path

import numpy as np

OUT = Path('/data2/latent-basemap-research/openalex-search-20261122')
RUL = Path('/data2/latent-basemap-research/ruler-20261109')
Q19 = RUL / 'i' / 'q19'; QC = RUL / 'q25' / 'openalex-chain'
POOL = Path('/data/openalex-denseon/20261012T073823Z/candidate-pool')
STORE = POOL / 'embeddings.f16.npy'; META = POOL / 'metadata'
CENT20 = RUL / 'g' / 't2' / 'openalex' / 'emeans-k1048576-n6000000' / 'centroids.npy'
TABLE = OUT / 'lance' / 'works.lance'
N = 18273675; D = 768
SEARCHABLE = 125130657


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def unit(x):
    x = np.asarray(x, np.float32); return x / np.linalg.norm(x, axis=-1, keepdims=True)


def rows():
    return np.load(Q19 / 'rows.i64.npy')


def queries():
    """R1's 4,096 OpenAlex development queries (unit float32) and their store rows, from the ruler (October env only)."""
    sys.path.insert(0, '/home/enjalot/code/latent-basemap')
    from experiments.ruler_20261109 import r1
    Qv, qi, qrows, _ = r1.queries('openalex'); return np.asarray(Qv, np.float32), np.asarray(qrows, np.int64)


def qcache():
    """The development queries cached as files so any environment can read them (written by s1.py qcache in the October env)."""
    z = np.load(OUT / 'queries.npz'); return z['Q'], z['qrows']


def truth():
    """Exact top 32 (cosine, float32 on unit rows) of each development query within the 18,273,675 rows, as row indices i."""
    z = np.load(Q19 / 'context.npz'); return z['top_idx'], z['top_sim']


def _io():
    try:
        d = dict(l.split(': ') for l in open('/proc/self/io').read().splitlines()); return int(d['read_bytes']), int(d['write_bytes'])
    except Exception:
        return 0, 0


class Cost:
    """Wall, CPU core-hours (self + waited children), peak RSS, bytes read/written, threads and load; done() appends to the ledger."""
    def __init__(self, tag):
        self.tag = tag; self.t0 = time.monotonic(); self.utc0 = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        self.r0 = [resource.getrusage(w) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]; self.io0 = _io(); self.load0 = os.getloadavg()[0]

    def done(self, ledger=True, **extra):
        r1 = [resource.getrusage(w) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
        cpu = sum((b.ru_utime - a.ru_utime) + (b.ru_stime - a.ru_stime) for a, b in zip(self.r0, r1)); io = _io()
        rec = dict(tag=self.tag, start_utc=self.utc0, end_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), wall_s=round(time.monotonic() - self.t0, 1),
                   cpu_core_h=round(cpu / 3600, 3), peak_rss_gib=round(max(r.ru_maxrss for r in r1) / 2**20, 2), read_gib=round((io[0] - self.io0[0]) / 2**30, 2),
                   written_gib=round((io[1] - self.io0[1]) / 2**30, 2), threads=os.environ.get('OMP_NUM_THREADS'), load1_start=round(self.load0, 1),
                   load1_end=round(os.getloadavg()[0], 1), **extra)
        if ledger:
            with open(OUT / 'cpu-ledger.jsonl', 'a') as f:
                f.write(json.dumps(rec) + '\n')
        return rec


def gpu_ledger(tag, seconds, note=''):
    p = OUT / 'gpu-ledger.md'
    if not p.exists():
        p.write_text('# GPU ledger (lease-held hours)\n\n| UTC | stage | GPU h | note |\n| --- | --- | ---: | --- |\n')
    with open(p, 'a') as f:
        f.write(f"| {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} | {tag} | {seconds / 3600:.3f} | {note} |\n")


def lease(tag):
    """The ruler's GPU lease (fail-closed wait for free memory, 26 GiB torch cap); October env only."""
    sys.path.insert(0, '/home/enjalot/code/latent-basemap')
    from experiments.ruler_20261109.t2 import lease as Lz
    return Lz(f'oas-{tag}')


def du(p):
    p = Path(p); return sum(f.stat().st_size for f in p.rglob('*') if f.is_file()) if p.is_dir() else p.stat().st_size


def busy_cores(seconds=3.0, exclude=()):
    """CPU cores used by every other process over `seconds`, from /proc/<pid>/stat utime+stime (process-level counters)."""
    hz = os.sysconf('SC_CLK_TCK')
    def snap():
        s = {}
        for p in os.listdir('/proc'):
            if p.isdigit() and int(p) not in exclude:
                try:
                    f = open(f'/proc/{p}/stat').read().rsplit(')', 1)[1].split(); s[p] = int(f[11]) + int(f[12])
                except Exception:
                    pass
        return s
    a = snap(); t = time.monotonic(); time.sleep(seconds); b = snap(); dt = time.monotonic() - t
    return sum(max(0, b[k] - a.get(k, b[k])) for k in b) / hz / dt
