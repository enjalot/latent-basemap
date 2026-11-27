"""Q25 item 3 (CPU bookkeeping, read only): how Q19's 18,273,675 OpenAlex rows relate to the 125,130,657 searchable works.
Lance env (pyarrow). Writes q25/openalex-corpus/corpus.json."""
import json, glob, re, collections
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
D = Path('/data/openalex-denseon/20261012T073823Z'); OUT = Path('/data2/latent-basemap-research/ruler-20261109/q25/openalex-corpus')
Q19 = np.load('/data2/latent-basemap-research/ruler-20261109/i/q19/rows.i64.npy')
inv = json.loads((D / 'inventory.json').read_text()); cp = json.loads((D / 'candidate-pool' / 'selection.json').read_text())
qs = json.loads((D / 'qualified-selection' / 'complete.json').read_text())
pool = np.load(D / 'qualified-selection' / 'pool_store_rows.u32.npy'); ca = np.load(D / 'cluster-sampling-100000-1024' / 'cluster_aware_store_rows.u32.npy')
rec = dict(searchable=inv['searchable'], all_rows=inv['rows'], candidate_pool=cp['rows'], candidate_roles=cp['roles'], candidate_sampling=cp['sampling'], qualified_pool_rows=int(qs['pool_rows']),
           cluster_aware_candidates=int(len(ca)), q19_rows=int(len(Q19)))
inpool = np.isin(Q19, pool); rec['q19_in_qualified_pool'] = int(inpool.sum()); rec['q19_in_cluster_aware_candidates'] = int(np.isin(Q19, ca).sum())
pos = np.full(int(pool.max()) + 1, -1, np.int64); pos[pool] = np.arange(len(pool)); qp = pos[Q19[inpool]]
rec['q19_pool_priority_position'] = dict(min=int(qp.min()), median=float(np.median(qp)), max=int(qp.max()), share_in_first_12M=float((qp < 12_000_000).mean()))
rec['q19_share_of_searchable'] = len(Q19) / inv['searchable']
# metadata of the candidate pool (local): field and year of Q19's rows and of the whole qualified pool
fields = collections.Counter(); years = collections.Counter(); pf = collections.Counter(); py = collections.Counter(); want = np.zeros(int(max(Q19.max(), pool.max())) + 1, bool); want[Q19] = True
inp = np.zeros_like(want); inp[pool] = True
for f in sorted(glob.glob(str(D / 'candidate-pool' / 'metadata' / '*.parquet'))):
    t = pq.read_table(f, columns=['store_row', 'year', 'field']); sr = t['store_row'].to_numpy().astype(np.int64); yr = t['year'].to_numpy(); fd = np.asarray(t['field'].to_pylist(), object)
    m = want[sr]; years.update(yr[m].tolist()); fields.update(fd[m].tolist()); m2 = inp[sr]; py.update(yr[m2].tolist()); pf.update(fd[m2].tolist())
# the full corpus: rows per publication year from the inventory's file list (all 203.7M rows; searchable-only counts and the field column are not local)
fy = collections.Counter()
for f in inv['files']:
    m = re.match(r'data/(\d{4}|[^/]+)/', f['path']); fy[m.group(1) if m else 'other'] += f['rows']
rec['q19_field'] = dict(fields.most_common()); rec['pool_field'] = dict(pf.most_common()); rec['q19_year'] = {str(k): v for k, v in sorted(years.items())}; rec['pool_year'] = {str(k): v for k, v in sorted(py.items())}
rec['corpus_year_all_rows'] = dict(sorted(fy.items())); rec['corpus_field'] = 'not local: only parquet footers of the full corpus are on gsv (column statistics, no values)'
(OUT / 'corpus.json').write_text(json.dumps(rec, indent=1)); print(json.dumps({k: v for k, v in rec.items() if not isinstance(v, dict) or k.startswith('q19_pool') or k == 'candidate_roles'}, indent=1))
