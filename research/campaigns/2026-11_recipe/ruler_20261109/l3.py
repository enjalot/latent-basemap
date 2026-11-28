"""L3: is a layout's fine structure a function of the neighbors?

255K OpenAlex panel only: store rows 0..249,999 are references, 250,000..254,999 the 5,000
queries; rows >= 255,000 are never read. Three seeded window layouts
(potts2-s{42,43,44}-...-trustfermi_tau0.1-r1-u8192) fitted references and queries jointly.

Relations: for each query, the true 15 neighbors (validation source truth) that a layout
recovers among the query's 15 nearest map references, with the query at its fitted position.
'shared' = recovered by all three layouts; 'own' = recovered only by this layout.

1. placement: hold the queries out and place them from their 15 nearest references in the
   embedding (position of the nearest one, and the mean of all 15), references fixed.
2. students: one MLP per layout trained on the 250K references (embedding -> layout
   coordinates), queries placed by the student, references fixed at the layout's coordinates.
Each placement is scored on the shared and own relations of the same layout.
"""
import json, sys, time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

R = '/data/openalex-denseon/20261012T073823Z'
F = Path('/data/latent-basemap/sandbox/openalex-windows-20261024/fits')
TAIL = 'tsne15_heavy-s{s}-swap_semantic-p512-s{s}-trustfermi_tau0.1-r1-u8192-s{s}'
OUT = Path('/data2/latent-basemap-research/ruler-20261109/l3')
NREF, NQ = 250000, 5000
SEEDS = (42, 43, 44)


def layout(s):
    p = F / f'oa-2000000-N2-common-v3-potts2-s{s}-{TAIL.format(s=s)}/coordinates.f64.npy'
    y = np.load(p, mmap_mode='r'); assert y.shape[0] >= NREF + NQ
    return np.asarray(y[:NREF + NQ], np.float64)


def emb():
    E = np.load(f'{R}/candidate-pool/embeddings.f16.npy', mmap_mode='r')[:NREF + NQ].astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    return E


def truth():
    d = f'{R}/validation/source-truth'
    off = np.load(f'{d}/offsets.u64.npy').astype(np.int64); idx = np.load(f'{d}/reference_indices.u32.npy').astype(np.int64)
    assert len(off) == NQ + 1 and idx.max() < NREF
    return [set(idx[off[i]:off[i + 1]].tolist()) for i in range(NQ)]


def recovered(Yref, Yq, T):
    I = cKDTree(Yref).query(Yq, k=15, workers=8)[1]
    return [T[i] & set(I[i].tolist()) for i in range(NQ)]


def share(rec, rel):
    """Share of the relation set recovered, pooled over queries."""
    tot = sum(len(r) for r in rel)
    return 100 * sum(len(a & r) for a, r in zip(rec, rel)) / max(tot, 1)


def anchors(E):
    p = OUT / 'source15.npy'
    if p.exists():
        return np.load(p)
    I = np.empty((NQ, 15), np.int64); R_ = E[:NREF]
    for a in range(0, NQ, 500):
        s = E[NREF + a:NREF + a + 500] @ R_.T
        I[a:a + 500] = np.argsort(-s, axis=1, kind='stable')[:, :15]
    np.save(p, I); return I


def relations():
    T = truth(); Ys = {s: layout(s) for s in SEEDS}
    rec = {s: recovered(Ys[s][:NREF], Ys[s][NREF:], T) for s in SEEDS}
    shared = [rec[42][i] & rec[43][i] & rec[44][i] for i in range(NQ)]
    own = {s: [rec[s][i] - set().union(*[rec[t][i] for t in SEEDS if t != s]) for i in range(NQ)] for s in SEEDS}
    return T, Ys, rec, shared, own


def placement():
    OUT.mkdir(parents=True, exist_ok=True)
    T, Ys, rec, shared, own = relations(); E = emb(); A = anchors(E)
    res = dict(fitted={str(s): dict(B15=100 * np.mean([len(r) for r in rec[s]]) / 15) for s in SEEDS},
               shared_per_query=float(np.mean([len(x) for x in shared])), own_per_query={str(s): float(np.mean([len(x) for x in own[s]])) for s in SEEDS},
               truth_true_neighbors_in_source15=float(np.mean([len(T[i] & set(A[i].tolist())) for i in range(NQ)])))
    for s in SEEDS:
        Y = Ys[s]; r = res.setdefault(str(s), {})
        for name, Yq in (('nearest_source', Y[A[:, 0]]), ('mean_source15', Y[A].mean(axis=1))):
            got = recovered(Y[:NREF], Yq, T)
            r[name] = dict(B15=100 * np.mean([len(g) for g in got]) / 15, shared=share(got, shared), own=share(got, own[s]))
        r['fitted'] = dict(B15=res['fitted'][str(s)]['B15'], shared=share(rec[s], shared), own=share(rec[s], own[s]))
    (OUT / 'placement.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


def student(s, width=1024, layers=4, epochs=60, batch=4096, tag=''):
    """Small MLP copying layout s from the embedding; trained on the 250K references only."""
    import torch
    from basemap.run_controller import GpuLease
    lease = GpuLease(timeout=None, controller_id=f'ruler-l3-student-s{s}'); lease.acquire()
    try:
        torch.manual_seed(s); torch.use_deterministic_algorithms(True)
        E = emb(); Y = layout(s); mu, sd = Y[:NREF].mean(0), Y[:NREF].std(0)
        x = torch.as_tensor(E[:NREF], device='cuda'); y = torch.as_tensor(((Y[:NREF] - mu) / sd).astype(np.float32), device='cuda')
        mods = [torch.nn.Linear(768, width), torch.nn.GELU()]
        for _ in range(layers - 2):
            mods += [torch.nn.Linear(width, width), torch.nn.GELU()]
        net = torch.nn.Sequential(*mods, torch.nn.Linear(width, 2)).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        steps = epochs * (NREF // batch); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
        t = time.monotonic(); g = torch.Generator(device='cuda').manual_seed(s)
        for ep in range(epochs):
            perm = torch.randperm(NREF, device='cuda', generator=g)
            for b in range(NREF // batch):
                i = perm[b * batch:(b + 1) * batch]
                loss = torch.nn.functional.mse_loss(net(x[i]), y[i]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        with torch.no_grad():
            q = net(torch.as_tensor(E[NREF:], device='cuda')).cpu().numpy() * sd + mu
            rtrain = torch.cat([net(x[a:a + 65536]) for a in range(0, NREF, 65536)]).cpu().numpy() * sd + mu
        seconds = time.monotonic() - t
    finally:
        lease.release()
    d = OUT / f'student{tag}-s{s}'; d.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=net.state_dict(), mu=mu, sd=sd, width=width, layers=layers, epochs=epochs), d / 'model.pt')
    np.save(d / 'query.npy', q); np.save(d / 'reference-fit.npy', rtrain)
    (d / 'train.json').write_text(json.dumps(dict(seconds=seconds, final_loss=float(loss), train_rmse_over_sd=float(np.sqrt(((rtrain - Y[:NREF]) / sd) ** 2).mean()))))
    print('student', s, round(seconds), 's loss', float(loss), flush=True)


def students(tag='', **kw):
    for s in SEEDS:
        if not (OUT / f'student{tag}-s{s}' / 'query.npy').exists():
            student(s, tag=tag, **kw)
    T, Ys, rec, shared, own = relations(); res = {}
    for s in SEEDS:
        Y = Ys[s]; q = np.load(OUT / f'student{tag}-s{s}' / 'query.npy')
        got = recovered(Y[:NREF], q, T)
        res[str(s)] = dict(student=dict(B15=100 * np.mean([len(g) for g in got]) / 15, shared=share(got, shared), own=share(got, own[s])),
                          query_error_over_nn15_radius=float(np.median(np.linalg.norm(q - Y[NREF:], axis=1) / cKDTree(Y[:NREF]).query(Y[NREF:], k=15, workers=8)[0][:, -1])),
                          **json.loads((OUT / f'student{tag}-s{s}' / 'train.json').read_text()))
    (OUT / f'students{tag}.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


def students_long():
    students(tag='-long', width=2048, layers=4, epochs=1500)


if __name__ == '__main__':
    globals()[sys.argv[1]]()
