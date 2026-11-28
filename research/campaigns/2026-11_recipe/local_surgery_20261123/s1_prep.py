"""S1 prep: construct Tier 1 T0 (~15.3M) / T1 (~4.0M) split from m/hunt-monet (19,334,153 rows).

Selection rule (plan-local-surgery-map-updates-20261123.md, seed 0):
- Take the 145 containers of world-monet-v1-leaf16 (m/hunt-monet/labels-l1.i32.npy), cut by vector
  similarity without consulting the map.
- Compute each container's unit mean vector in PCA-768 space, and its isolation = max cosine to any
  other container's mean vector (lower cosine = more isolated).
- Split the 145 containers into thirds by isolation: most isolated [0:48], middle [48:96], least
  isolated [96:145]. With np.random.default_rng(0), pick 4 from each third -> 12 withheld domains.
- From the remaining 133 containers (sorted by isolation into thirds [0:44], [44:88], [88:133]),
  pick 1 from each third -> 3 doubled domains.
- Split rows:
  - 12 withheld domains: 100% in T1 (group = 'novel').
  - 3 doubled domains: 50% in T0, 50% in T1 (group = 'familiar_doubled') so arrival literally 2.0x their mass.
  - Remaining 130 familiar domains: uniform random subset (~11% so total familiar T1 = ~2.0M) in T1
    (group = 'familiar_regular'), rest in T0.
- Queries (4,096 total, seed 0, all inside T0+T1; own row excluded when scoring):
  - 1,536 old (uniform from T0)
  - 1,280 new familiar (1,024 regular familiar + 256 doubled familiar)
  - 1,280 new novel (stratified across the 12 withheld domains: ~106-107 per domain, so the 4 least
    isolated domains have ~426 queries for high-precision reporting).

Outputs under /data2/latent-basemap-research/local-surgery-20261123/t1/:
- split.json: full metadata (withheld ids, isolations, doubled ids, counts, query breakdown)
- t0_pos.i32.npy: sorted m/hunt-monet row indices in T0
- t1_pos.i32.npy: sorted m/hunt-monet row indices in T1
- t1_kind.u8.npy: 0 = familiar_regular, 1 = familiar_doubled, 2 = novel (aligned with t1_pos)
- t1_domain.i16.npy: original leaf16 container id (0..144) for each T1 row
- queries.npz: q_m1_pos (4096,), q_group (0=old, 1=new_fam_reg, 2=new_fam_dbl, 3=new_novel_most,
  4=new_novel_mid, 5=new_novel_least), q_domain (4096,)
"""
import json, sys, time
from pathlib import Path
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123.common import M1, T1, log, log_ledger, check_disk


def main():
    T1.mkdir(parents=True, exist_ok=True)
    if (T1 / 'split.json').exists():
        log('s1_prep already done')
        return
    check_disk(forecast_gib=1.0, tag='s1_prep')
    t0 = time.monotonic()

    X = np.load(M1 / 'pca768.f16.npy', mmap_mode='r')
    L1 = np.load(M1 / 'labels-l1.i32.npy')
    N, D = X.shape
    K = int(L1.max()) + 1
    assert N == 19334153 and K == 145, (N, K)

    # 1. Exact container mean unit vectors in one streaming pass
    sums = np.zeros((K, D), dtype=np.float64)
    counts = np.bincount(L1, minlength=K)
    CH = 1 << 20
    for a in range(0, N, CH):
        b = min(N, a + CH)
        blk = np.asarray(X[a:b], dtype=np.float32)
        lab = L1[a:b]
        A = sp.csr_matrix((np.ones(b - a, np.float32), (lab, np.arange(b - a))), shape=(K, b - a))
        sums += A @ blk
    means = sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-12)

    # Isolation = max cosine similarity to any OTHER container's mean vector
    sim = means @ means.T
    np.fill_diagonal(sim, -2.0)
    nn_other = sim.argmax(axis=1)
    iso = sim.max(axis=1)  # lower = more isolated

    order = np.argsort(iso)  # ascending: most isolated first
    thirds = [order[:48], order[48:96], order[96:]]
    rng = np.random.default_rng(0)
    withheld_by_tier = {}
    withheld = []
    for name, bucket in zip(('most_isolated', 'middle_isolated', 'least_isolated'), thirds):
        pick = np.sort(rng.choice(bucket, size=4, replace=False)).tolist()
        withheld_by_tier[name] = pick
        withheld.extend(pick)
    withheld_set = set(withheld)

    rem_order = np.array([c for c in order if c not in withheld_set], dtype=np.int64)
    assert len(rem_order) == 133
    rem_thirds = [rem_order[:44], rem_order[44:88], rem_order[88:]]
    doubled = []
    for bucket in rem_thirds:
        doubled.append(int(rng.choice(bucket, size=1, replace=False)[0]))
    doubled.sort()
    doubled_set = set(doubled)

    log('withheld (12):', withheld_by_tier)
    log('doubled (3):', doubled, 'sizes:', [int(counts[c]) for c in doubled])

    # 2. Assign every row to T0 or T1
    is_withheld = np.isin(L1, withheld)
    is_doubled = np.isin(L1, doubled)
    is_reg_fam = ~(is_withheld | is_doubled)

    n_novel = int(is_withheld.sum())
    # Split each doubled domain 50/50 into T0 and T1
    t1_mask = is_withheld.copy()
    t1_kind_full = np.full(N, 255, dtype=np.uint8)
    t1_kind_full[is_withheld] = 2  # novel

    n_dbl_t1 = 0
    for c in doubled:
        idx = np.flatnonzero(L1 == c)
        half = len(idx) // 2
        sel = rng.choice(idx, size=half, replace=False)
        t1_mask[sel] = True
        t1_kind_full[sel] = 1  # familiar_doubled
        n_dbl_t1 += len(sel)

    # Sample regular familiar rows for T1 so total familiar T1 = 2,000,000
    target_fam_t1 = 2_000_000
    need_reg = max(0, target_fam_t1 - n_dbl_t1)
    reg_idx = np.flatnonzero(is_reg_fam)
    sel_reg = rng.choice(reg_idx, size=need_reg, replace=False)
    t1_mask[sel_reg] = True
    t1_kind_full[sel_reg] = 0  # familiar_regular

    t0_pos = np.flatnonzero(~t1_mask).astype(np.int32)
    t1_pos = np.flatnonzero(t1_mask).astype(np.int32)
    t1_kind = t1_kind_full[t1_pos]
    t1_domain = L1[t1_pos].astype(np.int16)

    assert len(t0_pos) + len(t1_pos) == N
    assert (t1_kind < 3).all()

    # 3. Stratified development queries (4,096 total)
    q_old = np.sort(rng.choice(t0_pos, size=1536, replace=False))
    q_fam_reg = np.sort(rng.choice(t1_pos[t1_kind == 0], size=1024, replace=False))
    q_fam_dbl = np.sort(rng.choice(t1_pos[t1_kind == 1], size=256, replace=False))

    # 1,280 novel queries stratified across the 12 withheld domains
    q_nov_list, q_nov_grp = [], []
    per_dom = [107] * 8 + [106] * 4  # sums to 1280
    tier_code = {}
    for c in withheld_by_tier['most_isolated']: tier_code[c] = 3
    for c in withheld_by_tier['middle_isolated']: tier_code[c] = 4
    for c in withheld_by_tier['least_isolated']: tier_code[c] = 5
    for i, c in enumerate(withheld):
        dom_rows = np.flatnonzero(L1 == c).astype(np.int32)
        pick = np.sort(rng.choice(dom_rows, size=per_dom[i], replace=False))
        q_nov_list.append(pick)
        q_nov_grp.append(np.full(len(pick), tier_code[c], dtype=np.uint8))

    q_m1_pos = np.concatenate([q_old, q_fam_reg, q_fam_dbl] + q_nov_list).astype(np.int32)
    q_group = np.concatenate([
        np.full(len(q_old), 0, np.uint8),
        np.full(len(q_fam_reg), 1, np.uint8),
        np.full(len(q_fam_dbl), 2, np.uint8),
    ] + q_nov_grp).astype(np.uint8)
    q_domain = L1[q_m1_pos].astype(np.int16)
    assert len(q_m1_pos) == 4096 and len(np.unique(q_m1_pos)) == 4096

    np.save(T1 / 't0_pos.i32.npy', t0_pos)
    np.save(T1 / 't1_pos.i32.npy', t1_pos)
    np.save(T1 / 't1_kind.u8.npy', t1_kind)
    np.save(T1 / 't1_domain.i16.npy', t1_domain)
    np.savez(T1 / 'queries.npz', q_m1_pos=q_m1_pos, q_group=q_group, q_domain=q_domain)

    rec = {
        'n_total': int(N),
        'n_t0': int(len(t0_pos)),
        'n_t1': int(len(t1_pos)),
        'n_t1_novel': int(n_novel),
        'n_t1_familiar_regular': int(need_reg),
        'n_t1_familiar_doubled': int(n_dbl_t1),
        'withheld_by_tier': {
            k: [{'id': int(c), 'count': int(counts[c]), 'isolation_cos': round(float(iso[c]), 4), 'nearest_other': int(nn_other[c])}
                for c in v]
            for k, v in withheld_by_tier.items()
        },
        'doubled': [
            {'id': int(c), 'total_count': int(counts[c]), 't0_count': int(counts[c] - counts[c] // 2),
             't1_count': int(counts[c] // 2), 'isolation_cos': round(float(iso[c]), 4)}
            for c in doubled
        ],
        'query_counts': {
            'old': int((q_group == 0).sum()),
            'new_familiar_regular': int((q_group == 1).sum()),
            'new_familiar_doubled': int((q_group == 2).sum()),
            'new_novel_most_isolated': int((q_group == 3).sum()),
            'new_novel_middle_isolated': int((q_group == 4).sum()),
            'new_novel_least_isolated': int((q_group == 5).sum()),
        },
        'wall_s': round(time.monotonic() - t0, 2),
    }
    (T1 / 'split.json').write_text(json.dumps(rec, indent=1))
    log_ledger('cpu', 's1_prep', time.monotonic() - t0, n_t0=len(t0_pos), n_t1=len(t1_pos), n_novel=n_novel)
    log('s1_prep DONE:', json.dumps({k: rec[k] for k in ('n_t0', 'n_t1', 'n_t1_novel', 'n_t1_familiar_regular', 'n_t1_familiar_doubled', 'query_counts')}))


if __name__ == '__main__':
    main()
