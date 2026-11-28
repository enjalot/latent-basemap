"""Encode the first 2,000,000 rows of fineweb-edu chunked-120 with static models (CPU). Rows align with the MiniLM shards."""
import glob, json, re, sys, time, numpy as np, pyarrow.parquet as pq
from model2vec import StaticModel
W = '/data2/latent-basemap-research/static-embeddings-20261119'; N = 2_000_000
C = sorted(glob.glob('/data/chunks/fineweb-edu-sample-10BT-chunked-120/train/*.parquet'))
strip = re.compile(r'^\[CLS\]\s*|\s*\[SEP\]$')
def texts():
    left = N
    for c in C:
        t = pq.read_table(c, columns=['chunk_text'])['chunk_text'].to_pylist()[:left]
        yield [strip.sub('', x) for x in t]; left -= len(t)
        if left <= 0: return
rec = {}
for name in sys.argv[1:]:
    tag = name.split('/')[-1]; m = StaticModel.from_pretrained(name); out = np.lib.format.open_memmap(f'{W}/{tag}-2m.f16.npy', 'w+', np.float16, (N, m.embedding.shape[1]))
    a = 0; enc = 0.0; t0 = time.monotonic()
    for T in texts():
        t = time.monotonic(); X = m.encode(T, normalize=True, use_multiprocessing=False); enc += time.monotonic() - t
        assert X.shape == (len(T), out.shape[1]) and np.isfinite(X).all(); out[a:a + len(T)] = X; a += len(T); print(tag, a, round(enc, 1), flush=True)
    assert a == N; out.flush(); rec[tag] = dict(rows=N, dim=int(out.shape[1]), encode_seconds=enc, rows_per_second=N / enc, total_seconds=time.monotonic() - t0, multiprocessing=False)
    if not rec.get('sample'): rec['sample'] = T[:2]
    np.save(f'{W}/{tag}-vocab.f32.npy', m.embedding); json.dump([m.tokenizer.id_to_token(i) for i in range(m.tokenizer.get_vocab_size())], open(f'{W}/{tag}-vocab.json', 'w'))
    json.dump(rec, open(f'{W}/encode.json', 'w'), indent=1)
