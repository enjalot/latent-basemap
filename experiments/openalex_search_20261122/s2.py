"""S2: the DenseOn query encoder.

  verify             prompts read from the model's own config_sentence_transformers.json (must equal export.json's), and
                     the produced embeddings checked: dimension 768, unit norm, the query prompt changes the output
  texts              ~5, ~20 and ~60-token query texts (from titles of rows outside the population) -> s2/texts.json
  time <threads>     one query at a time on the CPU at <threads> (separate process per thread count): median / p95 per length,
                     RSS; waits for a quiet machine (other processes < 1 core) and records the background; three repeats
  gpu                once on the GPU for reference (October env, under the lease)
  titleq             500 works' titles encoded as queries (CPU, 8 threads) -> s2/titleq.npy; then exact.py file -> top 100
  titleq_score       how often the work is in its own title-query's top 10 / top 100
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

from common import OUT, N, Cost, log, rows, busy_cores

S2 = OUT / 's2'; S2.mkdir(parents=True, exist_ok=True)
MODEL = '/data/hf/hub/models--lightonai--DenseOn/snapshots/cb9947ebccb33862d24e3c7ca2edb25e51acd887'
EXPORT = Path('/data/openalex-denseon/20261012T073823Z/export.json')
SEED = 20261122


def load(device='cpu'):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(MODEL, device=device); cfg = json.loads(Path(MODEL, 'config_sentence_transformers.json').read_text())['prompts']
    ex = json.loads(EXPORT.read_text())['embedding']; assert cfg['query'] == ex['query_prompt'] and cfg['document'] == ex['document_prompt'], (cfg, ex)
    assert m.prompts.get('query') == cfg['query'], m.prompts; return m, cfg


def enc(m, texts, name='query'):
    return m.encode(texts, prompt_name=name, normalize_embeddings=True, convert_to_numpy=True, batch_size=64)


def verify():
    m, cfg = load(); t = ['sparse autoencoders for sentence embeddings', 'Climate change effects on coral reef ecosystems']
    q = enc(m, t, 'query'); d = enc(m, t, 'document'); raw = m.encode(t, normalize_embeddings=True); unnorm = m.encode(t[:1], prompt_name='query', normalize_embeddings=False)
    # the prompt is literally prepended: encoding 'query: ' + text with no prompt must equal the prompted call
    lit = m.encode([cfg['query'] + t[0]], normalize_embeddings=True)
    rec = dict(prompts=cfg, dim=int(q.shape[1]), norms=np.linalg.norm(q, axis=1).tolist(), unnormalized_norm=float(np.linalg.norm(unnorm)),
               cos_query_vs_document=(q * d).sum(1).tolist(), cos_query_vs_no_prompt=(q * raw).sum(1).tolist(), cos_prompted_vs_literal=float((q[0] * lit[0]).sum()),
               max_seq_length=m.max_seq_length, modules=[type(x).__name__ for x in m], pooling=str(getattr(m[1], 'pooling_mode', None) or m[1].get_config_dict()))
    assert rec['dim'] == 768 and all(abs(n - 1) < 1e-4 for n in rec['norms'])
    assert all(c < 0.999 for c in rec['cos_query_vs_document'] + rec['cos_query_vs_no_prompt']), 'the query prompt does not change the output'
    assert rec['cos_prompted_vs_literal'] > 0.9999
    (S2 / 'verify.json').write_text(json.dumps(rec, indent=1)); log(rec)


def texts():
    """Titles of works outside the population (pool rows not in Q19's 18.27M), by token count with the prompt excluded."""
    import glob, pyarrow.parquet as pq
    from common import META
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL); R = set(rows()[::1].tolist()) if False else None
    Rs = np.sort(rows()); out = {5: [], 20: [], 60: []}; pool = []
    for f in sorted(glob.glob(str(META / '*.parquet')))[:6]:
        t = pq.read_table(f, columns=['title', 'store_row']); sr = t['store_row'].to_numpy().astype(np.int64); p = np.searchsorted(Rs, sr); p[p >= len(Rs)] = 0
        keep = Rs[p] != sr; pool += [x for x, k in zip(t['title'].to_pylist(), keep) if k and x]
    rng = np.random.default_rng(SEED); rng.shuffle(pool); ntok = lambda s: len(tok(s, add_special_tokens=False)['input_ids'])
    for s in pool:
        n = ntok(s)
        if 4 <= n <= 6 and len(out[5]) < 60:
            out[5].append(s)
        elif 18 <= n <= 22 and len(out[20]) < 60:
            out[20].append(s)
        if all(len(v) >= 60 for v in (out[5], out[20])):
            break
    i = 0
    while len(out[60]) < 60:   # ~60 tokens: join titles until 57-63 tokens
        s = ''
        while ntok(s) < 57:
            s = (s + '. ' + pool[i]).strip('. '); i += 1
        if ntok(s) <= 63:
            out[60].append(s)
    rec = {str(k): dict(texts=v, tokens=[ntok(x) for x in v]) for k, v in out.items()}; (S2 / 'texts.json').write_text(json.dumps(rec, indent=1))
    log({k: (len(v['texts']), float(np.median(v['tokens']))) for k, v in rec.items()})


def _quiet(limit=1.0, need=3, wait=30):
    """Wait until other processes use < limit cores in `need` consecutive 3-second windows; return the readings."""
    me = {os.getpid()}; reads = []
    while True:
        b = busy_cores(3.0, exclude=me); reads.append(round(b, 2)); reads = reads[-need:]
        if len(reads) == need and max(reads) < limit:
            return reads
        log('waiting for a quiet machine, other processes', b, 'cores'); time.sleep(wait)


def time_(threads):
    import torch, psutil, threading
    threads = int(threads); torch.set_num_threads(threads); torch.set_num_interop_threads(1)
    m, _ = load(); T = json.loads((S2 / 'texts.json').read_text()); rep = []; pr = psutil.Process()
    for k in T:  # warm-up
        enc(m, T[k]['texts'][:5])
    for r in range(3):
        bg0 = _quiet(); res = {}
        # background sampled while timing, by a side thread reading process counters of everything but this process
        bgs = []; stop = threading.Event()
        def side():
            while not stop.is_set():
                bgs.append(busy_cores(2.0, exclude={os.getpid()}) - 0)  # includes our own threads? no: own pid excluded
        th = threading.Thread(target=side, daemon=True); th.start()
        for k, v in T.items():
            ts = []
            for s in v['texts'][:50]:
                t0 = time.perf_counter(); e = enc(m, [s]); ts.append(1000 * (time.perf_counter() - t0)); assert e.shape == (1, 768)
            res[k] = dict(median_ms=float(np.median(ts)), p95_ms=float(np.quantile(ts, .95)), n=len(ts), tokens_median=float(np.median(v['tokens'][:50])))
        stop.set(); th.join()
        rep.append(dict(repeat=r, background_before=bg0, background_during=dict(median=float(np.median(bgs)) if bgs else None, max=float(max(bgs)) if bgs else None), results=res))
        log(threads, r, res)
    rec = dict(threads=threads, rss_gib=pr.memory_info().rss / 2**30, torch=torch.__version__, repeats=rep,
               summary={k: dict(median_ms=float(np.median([x['results'][k]['median_ms'] for x in rep])), p95_ms=float(np.median([x['results'][k]['p95_ms'] for x in rep])),
                                spread_median_ms=float(np.ptp([x['results'][k]['median_ms'] for x in rep]))) for k in T})
    (S2 / f'time-t{threads}.json').write_text(json.dumps(rec, indent=1)); log(rec['summary'], rec['rss_gib'])


def gpu():
    import torch
    sys.path.insert(0, '/home/enjalot/code/latent-basemap/experiments/openalex_search_20261122')
    from common import lease, gpu_ledger
    T = json.loads((S2 / 'texts.json').read_text()); g = lease('s2-gpu'); t = time.monotonic()
    try:
        m, _ = load('cuda'); [enc(m, T[k]['texts'][:5]) for k in T]; res = {}
        for k, v in T.items():
            ts = []
            for s in v['texts'][:50]:
                torch.cuda.synchronize(); t0 = time.perf_counter(); enc(m, [s]); torch.cuda.synchronize(); ts.append(1000 * (time.perf_counter() - t0))
            res[k] = dict(median_ms=float(np.median(ts)), p95_ms=float(np.quantile(ts, .95)))
        mem = torch.cuda.max_memory_allocated() / 2**30; sec = time.monotonic() - t
    finally:
        g.release()
    gpu_ledger('s2-gpu-encoder', sec, 'single-query timing'); rec = dict(results=res, peak_alloc_gib=mem, device=torch.cuda.get_device_name(0)); (S2 / 'time-gpu.json').write_text(json.dumps(rec, indent=1)); log(rec)


def titleq():
    import torch, pyarrow.parquet as pq, lance
    torch.set_num_threads(8); from common import TABLE
    rng = np.random.default_rng(SEED); pick = np.sort(rng.choice(N, 500, replace=False)); ds = lance.dataset(str(TABLE))
    t = ds.take(pick, columns=['i', 'title']).to_pydict(); assert t['i'] == pick.tolist(); m, _ = load(); E = enc(m, [x or '' for x in t['title']])
    assert E.shape == (500, 768); np.save(S2 / 'titleq.npy', E.astype(np.float32)); np.save(S2 / 'titleq-rows.npy', pick); (S2 / 'titleq-titles.json').write_text(json.dumps(t['title']))


def titleq_score():
    pick = np.load(S2 / 'titleq-rows.npy'); z = np.load(S2 / 'titleq.top100.npz'); I = z['idx']; hit = I == pick[:, None]
    rank = np.where(hit.any(1), hit.argmax(1), 999)
    rec = dict(n=len(pick), in_top1=float((rank < 1).mean()), in_top10=float((rank < 10).mean()), in_top100=float((rank < 100).mean()),
               self_sim_median=None)
    (S2 / 'titleq.json').write_text(json.dumps(rec, indent=1)); log(rec)


if __name__ == '__main__':
    f = sys.argv[1]; globals()['time_' if f == 'time' else f](*sys.argv[2:])
