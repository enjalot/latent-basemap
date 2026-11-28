"""F3 rows: OpenAlex store rows usable for training, in no query, reference, sealed, confirmation or reserve role.

Candidates are rows already in a training role (the benchmark's train_4m and the universality campaign's
train_A/B/C 4M streams), since training-role reuse is permitted. Removed: any row in or sharing an identity
component with the ruler's dev queries or proj_8m references; the benchmark's protected registry (v3); the
universality campaign's held-out, sealed, dev and clean-reference roles; store rows below 260,000 (the 255K
panel and the initial evaluation rows). test_queries is not opened: benchmark roles are component-disjoint by
construction and universality eligibility already excluded it. Writes f/f3/train-rows.u32.npy (a seeded
permutation) and manifest.json."""
import hashlib, json, time
from pathlib import Path
import numpy as np

B = Path('/data2/latent-basemap-research/benchmark-20261019/datasets/openalex-denseon')
U = Path('/data2/latent-basemap-research/universality-capacity-20261028/data/openalex')
OUT = Path('/data2/latent-basemap-research/ruler-20261109/f/f3')
NSTORE = 24260000; SEED = 20261112
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
t = time.monotonic(); rec = dict(inputs={})
def load(p):
    rec['inputs'][str(p)] = sha(p); return np.load(p).astype(np.int64)
cand = np.zeros(NSTORE, bool); src = {}
for p in [B / 'roles-rowwise-v1/train_4m.source_rows.i64.npy'] + [U / f'roles/stream_{x}.rows.u32.npy' for x in 'ABC']:
    r = load(p); src[p.name] = len(r); cand[r] = True
rec['candidates_by_role'] = src; rec['candidate_union'] = int(cand.sum())
bad = np.zeros(NSTORE, bool); why = {}
def drop(name, rows):
    rows = np.asarray(rows, np.int64); why[name] = int(cand[rows].sum()); bad[rows] = True
eval_rows = [load(B / 'roles-rowwise-v1/dev_queries.source_rows.i64.npy'), load(B / 'roles-rowwise-v1/proj_8m.source_rows.i64.npy')]
drop('ruler dev_queries + proj_8m', np.concatenate(eval_rows))
comp = load(U / 'components.u32.npy'); elig = np.zeros(NSTORE, bool); elig[load(U / 'eligible.u32.npy')] = True
ev = np.concatenate(eval_rows); ev = ev[elig[ev]]
hit = np.isin(comp, np.unique(comp[ev])) & elig
drop('identity components shared with ruler dev/proj_8m', np.flatnonzero(hit))
drop('benchmark protected v3', load(B / 'identity/protected_store_rows.v3.u32.npy'))
drop('benchmark dev identity components', load(B / 'roles-rowwise-v1/dev_queries.identity_components.source_rows.u64.npy'))
for role in ('alignment_check', 'alignment_fit', 'calibration', 'confirmation_sealed', 'dev', 'reference_clean', 'fitted_A', 'fitted_B', 'fitted_C'):
    drop(f'universality {role}', load(U / f'roles/{role}.rows.u32.npy'))
drop('store rows below 260000', np.arange(260000))
keep = np.flatnonzero(cand & ~bad)
rec.update(removed_from_candidates=why, free_rows=int(len(keep)))
rows = np.random.default_rng(SEED).permutation(keep).astype(np.uint32)
OUT.mkdir(parents=True, exist_ok=True); np.save(OUT / 'train-rows.u32.npy', rows)
rec.update(output=str(OUT / 'train-rows.u32.npy'), output_sha256=sha(OUT / 'train-rows.u32.npy'), order=f'numpy default_rng({SEED}).permutation',
           note='reference_serving (universality) is the training union plus clean references by construction, so it is not treated as a reference role here; its clean part is removed',
           check=dict(disjoint_from_proj8m=bool(not np.isin(rows, eval_rows[1]).any()), disjoint_from_dev=bool(not np.isin(rows, eval_rows[0]).any()),
                      disjoint_from_protected=bool(not np.isin(rows, load(B / 'identity/protected_store_rows.v3.u32.npy')).any()),
                      contains_train_2m=float(np.isin(load(B / 'roles-rowwise-v1/train_2m.source_rows.i64.npy'), rows).mean())),
           seconds=time.monotonic() - t)
(OUT / 'manifest.json').write_text(json.dumps(rec, indent=1)); print(json.dumps({k: v for k, v in rec.items() if k != 'inputs'}, indent=1))
