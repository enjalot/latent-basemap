"""Part L, L3: places and names.

Places are J2's chosen stable core sets (complete.json 'pick'; core labels seed 0 over Q10's centroids) at about 150 and
about 2,048. A row is in a place if its Q10 centroid is a core centroid of that place. A 2,048-level place's parent is the
150-level place holding most of its rows (none if most of its rows are between places at 150).

  shape <space>      pinned env, CPU: hull measures (hunt-lab's) for places and for Leiden containers at working-build,
                     flat and network positions; container densest-30% against its core; Q9 leaves a place owns
  passages <space>   CPU: per place, 15 passages nearest its mean + 15 at random (naming set A), another 30 (set B), 10 held
                     out for the membership test (MiniLM chunk text; OpenAlex titles)
  names <space>      GPU (holds the lease): qwen2.5:32b through ollama names every place (level 150, then 2,048 with the
                     parent's name in the prompt); membership tests and the floor on all 150-level places and a seeded
                     sample of 300 at 2,048; seeds (set B names) on the 150 level
  openalex_agree     the review's label scorer: a place's name against its majority field / subfield
  sheets monet       hunt-lab venv: contact sheets of 36 pool thumbnails per 150-level place
  export <space>     l/l3/<space>/places.json
"""
import json, os, re, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault('T1_BUILD', 'n6')
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109'); OUT = ROOT / 'l' / 'l3'; J2 = ROOT / 'j' / 'j2'
OLLAMA = os.environ.get('L3_OLLAMA', 'http://127.0.0.1:11435')  # own server (ruler-ollama), one parallel slot, so the 32B model stays on the GPU
SEED = 20261118; TARGETS = (150, 2048); MODEL = 'qwen2.5:32b-instruct-q4_K_M'  # the system ollama's tag for qwen2.5 32b


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def sd(s):
    p = OUT / s; p.mkdir(parents=True, exist_ok=True); return p


def places(s):
    """Row-level place labels at each target (-1 = between places), the parent of each 2,048-level place, and Q10 labels."""
    from experiments.ruler_20261109 import j2
    z = np.load(J2 / s / 'complete.npz'); lab10 = np.asarray(j2.labels10(s)); out = {}
    for T in TARGETS:
        core = z[f'core-k{T}-s0']; _, inv = np.unique(core[core >= 0], return_inverse=True); c = np.full(len(core), -1, np.int64); c[core >= 0] = inv; out[T] = c[lab10]
    a, b = out[150], out[2048]; m = b >= 0; k2 = int(b.max()) + 1; par = np.full(k2, -1, np.int64)
    pk, pc = np.unique(b[m].astype(np.int64) * 100000 + (a[m] + 1), return_counts=True); pb = pk // 100000; pa = pk % 100000 - 1
    for i in np.argsort(-pc):
        if par[pb[i]] == -1 and pa[i] >= 0 and pc[i] > 0.5 * (b == pb[i]).sum():
            par[pb[i]] = pa[i]
    return out, par, lab10


# ---------------------------------------------------------------- positions
def positions(s, kind):
    """Population-order map positions: working build, flat fine file, network."""
    G = ROOT / 'g' / 't1-n6'; H = ROOT / 'h' / 'h2'; Q19 = ROOT / 'i' / 'q19'
    if s == 'minilm':
        from experiments.ruler_20261109 import t1
        f = {'working': ROOT / 'j/minilm/maps/c21-18-15/layer.f32.npy', 'flat': G / 'layer-k21.f32.npy', 'network': G / 'network.f32.npy'}[kind]
        return np.asarray(np.load(f, mmap_mode='r')[t1.pop()], np.float32)
    if s == 'monet':
        f = {'working': ROOT / 'j/monet/maps/c20-18-15/layer.f32.npy', 'flat': H / 'layer-k20.f32.npy', 'network': H / 'network.f32.npy'}[kind]
        return np.asarray(np.load(f, mmap_mode='r'), np.float32)
    f = {'working': Q19 / 'layer-k20.f32.npy', 'flat': Q19 / 'layer-k20.f32.npy', 'network': Q19 / 'network.f32.npy'}[kind]   # OpenAlex 18.27M: Q19's flat 2^20 is its build
    return np.asarray(np.load(f, mmap_mode='r'), np.float32)


def shape(s):
    from experiments.ruler_20261109 import m1, j2
    p = sd(s) / 'shape.json'
    if p.exists():
        print('done'); return
    t0 = time.monotonic(); pl, par, lab10 = places(s); n = len(lab10); rng = np.random.default_rng(SEED); sample = np.sort(rng.choice(n, 2000000, replace=False))
    q10 = np.load(j2.q10dir(s) / 'leiden-k150-s0.npy') if s != 'openalex' else np.load(j2.q10dir(s) / 'leiden-k150-s0.npy')
    cont = {150: q10[lab10], 2048: np.load(j2.q10dir(s) / 'leiden-k2048-s0.npy')[lab10]}
    rec = dict(space=s, rows=n, places={T: dict(count=int(pl[T].max()) + 1, share_in_places=round(100 * float((pl[T] >= 0).mean()), 2)) for T in TARGETS}, maps={})
    rec['places'][2048]['with_parent'] = int((par >= 0).sum())
    kinds = ('working', 'flat', 'network') if s != 'openalex' else ('working', 'network')
    for kind in kinds:
        P = positions(s, kind); lo, hi = np.percentile(P[sample], .1, 0), np.percentile(P[sample], 99.9, 0); side = (hi - lo).max() * 1.04; c0 = (lo + hi) / 2
        U = np.clip((P - c0) / side + .5, 0, 1); del P; R = {}
        for T in (150,):
            Ps = U[sample]
            lp = pl[T][sample]; m = lp >= 0                                     # hulls over the sample: places (in-place rows) and containers
            R[f'places-{T}'] = m1.hulls(Ps[m], lp[m], np.arange(int(m.sum())))
            R[f'containers-{T}'] = m1.hulls(Ps, cont[T][sample].astype(np.int64), np.arange(len(sample)))
            # is a container's densest 30% on the map its core?  overlap of its densest-30% rows with its rows in places
            cs = cont[T][sample]; ov = []
            for ci in np.unique(cs):
                mm = np.flatnonzero(cs == ci)
                if len(mm) < 20:
                    continue
                X = Ps[mm]; d = np.linalg.norm(X - m1_mode(X), axis=1); dense = mm[d <= np.quantile(d, .3)]
                incore = pl[T][sample][mm] >= 0; ov.append((float((pl[T][sample][dense] >= 0).mean()), float(incore.mean())))
            ov = np.array(ov); R[f'dense30-in-places-{T}'] = dict(dense30_share_in_places_median=round(100 * float(np.median(ov[:, 0])), 2), container_share_in_places_median=round(100 * float(np.median(ov[:, 1])), 2))
        rec['maps'][kind] = R; log('shape', s, kind, json.dumps(R)[:400])
    # non-convex outline: Q9 centroid leaves a place owns
    lf = ROOT / 'i' / 'i3w' / s / 'leaves-centroid.npy'
    if lf.exists():
        leaf = np.load(lf, mmap_mode='r'); L = np.asarray(leaf); own = {}
        for T in TARGETS:
            pk, pc = np.unique(L.astype(np.int64) * 10000 + (pl[T] + 1), return_counts=True); lid = pk // 10000; plc = pk % 10000 - 1; tot = np.bincount(L)
            share = pc / tot[lid]; m = plc >= 0
            own[T] = dict(leaves_majority_place=int(((share > .5) & m).sum()), leaves_total=int(len(tot[tot > 0])),
                          share_of_place_rows_in_its_majority_leaves=round(100 * float(pc[(share > .5) & m].sum() / max(1, (pl[T] >= 0).sum())), 2),
                          median_share_in_owned_leaves=round(100 * float(np.median(share[(share > .5) & m])), 2))
        rec['leaves'] = own
    rec['seconds'] = time.monotonic() - t0; p.write_text(json.dumps(rec, indent=1, default=str)); log('shape', s, 'done')


def m1_mode(X, G=40):
    from scipy import ndimage
    v = np.minimum((X * G).astype(int), G - 1); occ = np.zeros((G, G, G)); np.add.at(occ, tuple(v.T), 1)
    occ = ndimage.gaussian_filter(occ, 1.0); return (np.array(np.unravel_index(occ.argmax(), occ.shape)) + .5) / G


# ---------------------------------------------------------------- passages
class Text:
    def __init__(self, s):
        self.s = s
        if s == 'minilm':
            from experiments.ruler_20261109 import t1
            from experiments.ruler_20261109.zoom_export import Full
            self.full = Full(); T1 = ROOT / 'g' / 't1-n6'; self.g = np.load(T1 / 'd2-global.i64.npy')[np.load(T1 / 'population-d2.u32.npy')]
        else:
            import glob
            import pyarrow.parquet as pq
            from experiments.ruler_20261109 import q19
            self.rows = q19.rows(); self.title = {}
            for f in sorted(glob.glob('/data/openalex-denseon/20261012T073823Z/candidate-pool/metadata/*.parquet')):
                t = pq.read_table(f, columns=['store_row', 'title', 'field', 'subfield']); self.title.update(zip(t.column('store_row').to_numpy().tolist(), zip(t.column('title').to_pylist(), t.column('field').to_pylist(), t.column('subfield').to_pylist())))

    def text(self, pos):
        if self.s == 'minilm':
            return self.full.text(self.g[pos])
        return [(self.title.get(int(self.rows[p])) or ('', None, None))[0] or '' for p in pos]

    def labels(self, pos):
        return [(self.title.get(int(self.rows[p])) or ('', None, None))[1:] for p in pos]


def vec(s):
    if s == 'minilm':
        from experiments.ruler_20261109 import t1, d2
        P = t1.pop(); rows = d2.Rows()
        return lambda pos: (lambda x: x / np.linalg.norm(x, axis=1, keepdims=True))(np.concatenate([np.asarray(rows.read(int(P[p]), int(P[p]) + 1), np.float32) for p in pos]))
    from experiments.ruler_20261109 import q19, t2
    st = np.load(t2.STORE, mmap_mode='r'); R = q19.rows()

    def g(pos):
        r = R[np.asarray(pos)]; o = np.argsort(r); x = np.empty((len(r), st.shape[1]), np.float32); x[o] = st[r[o]]; return x / np.linalg.norm(x, axis=1, keepdims=True)
    return g


def passages(s):
    """Per place: set A (15 nearest the place's mean among up to 4,000 sampled members + 15 random), set B (another 15 + 15),
    and a held-out test set of 10, none overlapping. Means are mass-weighted means of the place's core Q10 centroids."""
    from experiments.ruler_20261109 import j2
    p = sd(s) / 'passages.json'
    if p.exists():
        print('done'); return
    pl, par, lab10 = places(s); C = j2.C10(s); V = vec(s); rng = np.random.default_rng(SEED); out = {}; want = []
    # Phase 1: choose rows for every place (same draws, in the same order, as one pass would make).
    for lv in TARGETS:
        L = pl[lv]; o = np.argsort(L, kind='stable'); u, st = np.unique(L[o], return_index=True); st = np.r_[st, len(o)]; res = []
        for j, pid in enumerate(u):
            if pid < 0:
                continue
            mem = o[st[j]:st[j + 1]]; samp = np.sort(rng.choice(mem, min(len(mem), 4000), replace=False))
            cen = C[np.unique(lab10[samp])].mean(0); cen /= np.linalg.norm(cen)
            sims = V(samp) @ cen; near = samp[np.argsort(-sims)[:30]]; rest = rng.permutation(np.setdiff1d(samp, near))
            A = np.r_[near[:15], rest[:15]]; B = np.r_[near[15:30], rest[15:30]]; H = rest[30:40]
            res.append((pid, mem, samp, A, B, H)); want.append(np.r_[A, B, H])
            if j % 200 == 0:
                log('passages rows', s, lv, j, len(u))
        out[lv] = res
    # Phase 2: read every text once, grouped by file and row group (one pass instead of one row group per row).
    T = Text(s); ids = np.unique(np.concatenate(want)); tx = dict(zip(ids.tolist(), T.text(ids))); log('passages text', s, len(ids))
    for lv in TARGETS:
        out[lv] = [dict(id=int(pid), parent=int(par[pid]) if lv == 2048 else None, rows=int(len(mem)), A=[tx[int(i)] for i in A], B=[tx[int(i)] for i in B], held=[tx[int(i)] for i in H],
                        labels=(T.labels(samp[:500]) if s == 'openalex' else None)) for pid, mem, samp, A, B, H in out[lv]]
    p.write_text(json.dumps({str(k): v for k, v in out.items()})); log('passages', s, {k: len(v) for k, v in out.items()})


# ---------------------------------------------------------------- the language model
def ask(prompt, tries=3):
    import urllib.request
    body = json.dumps(dict(model=MODEL, prompt=prompt, stream=False, options=dict(temperature=0, num_ctx=4096, seed=0))).encode()
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(OLLAMA + '/api/generate', data=body, headers={'Content-Type': 'application/json'}), timeout=600) as r:
                return json.loads(r.read())['response']
        except Exception as e:
            log('ask retry', t, e); time.sleep(5)
    return ''


KIND = {'minilm': 'text passages from web pages', 'openalex': 'titles of scholarly works'}


def name_prompt(s, ps, parent=None):
    lines = '\n'.join(f'- {x[:300]}' for x in ps if x)
    par = f'This group sits inside a larger group named "{parent}". Name what makes this group distinct within it.\n' if parent else ''
    return (f'Here are {len(ps)} {KIND[s]} from one group of a large collection.\n{par}{lines}\n\n'
            'Give the group a name of at most five words, and one sentence describing what it holds.\n'
            'Answer exactly in this format:\nNAME: <name>\nSENTENCE: <sentence>')


def parse_name(r):
    n = re.search(r'NAME:\s*(.+)', r); st = re.search(r'SENTENCE:\s*(.+)', r)
    return (n.group(1).strip().strip('"') if n else r.strip().split('\n')[0][:60]), (st.group(1).strip() if st else '')


def test_prompt(s, name, sentence, items):
    lines = '\n'.join(f'{i + 1}. {x[:300]}' for i, x in enumerate(items))
    return (f'A group of {KIND[s]} is named "{name}": {sentence}\n\nBelow are {len(items)} items. Some belong to this group and some do not.\n{lines}\n\n'
            'List the numbers of the items that belong to the group, comma-separated, and nothing else.')


def run_test(s, name, sentence, own, other, rng):
    items = list(own) + list(other); lab = np.r_[np.ones(len(own)), np.zeros(len(other))]; o = rng.permutation(len(items))
    r = ask(test_prompt(s, name, sentence, [items[i] for i in o])); picked = {int(x) - 1 for x in re.findall(r'\d+', r) if 0 < int(x) <= len(items)}
    pred = np.array([1.0 if i in picked else 0.0 for i in range(len(items))]); return float((pred == lab[o]).mean())


def names(s):
    p = sd(s) / 'names.json'
    if p.exists():
        print('done'); return
    from experiments.ruler_20261109.t2 import lease as Lz
    P = {int(k): v for k, v in json.loads((sd(s) / 'passages.json').read_text()).items()}; rng = np.random.default_rng(SEED + 9); res = {'150': {}, '2048': {}}; t0 = time.monotonic()
    part = sd(s) / 'names.partial.json'
    if part.exists():  # names are deterministic (temperature 0, seed 0): resume from the last checkpoint
        res.update({k: v for k, v in json.loads(part.read_text()).items() if k in res})
    # L3_NAME_LEVELS=150 names (and tests) only the 150 level: the 2026-11-18 recovery ran under the 30 GPU-hour ceiling
    levels = tuple(int(v) for v in os.environ.get('L3_NAME_LEVELS', ','.join(map(str, TARGETS))).split(',')); res['levels_named'] = list(levels)
    g = Lz(f'l3-names-{s}')
    try:
        for lv in levels:
            for i, x in enumerate(P[lv]):
                if str(x['id']) in res[str(lv)]:
                    continue
                if i % 100 == 0:
                    part.write_text(json.dumps(res))
                parent = res['150'].get(str(x['parent']), {}).get('name') if lv == 2048 and x['parent'] is not None and x['parent'] >= 0 else None
                nm, st = parse_name(ask(name_prompt(s, x['A'], parent))); res[str(lv)][str(x['id'])] = dict(name=nm, sentence=st, parent=x['parent'], rows=x['rows'])
            log('names', s, lv, len(res[str(lv)]), round(time.monotonic() - t0), 's')
        # membership: all 150-level places, a seeded sample of 300 at 2,048; floor = a random other place's name
        for lv in levels:
            pool = P[lv]; tests = pool if lv == 150 else [pool[i] for i in np.sort(rng.choice(len(pool), min(300, len(pool)), replace=False))]
            for x in tests:
                others = [y for y in pool if y['id'] != x['id']]; oth = [rng.choice(others)['held'][rng.integers(0, 10)] for _ in range(10)]
                r = res[str(lv)][str(x['id'])]; r['membership'] = run_test(s, r['name'], r['sentence'], x['held'], oth, rng)
                fl = res[str(lv)][str(rng.choice(others)['id'])]; r['floor'] = run_test(s, fl['name'], fl['sentence'], x['held'], oth, rng)
                if lv == 150:  # seeds: a second name from set B; does each name pass the other's test set
                    nb, sb = parse_name(ask(name_prompt(s, x['B']))); r['nameB'] = nb; r['sentenceB'] = sb; r['membershipB'] = run_test(s, nb, sb, x['held'], oth, rng)
            log('tests', s, lv, round(time.monotonic() - t0), 's')
    finally:
        try:  # unload the model before giving the GPU back
            import urllib.request
            urllib.request.urlopen(urllib.request.Request(OLLAMA + '/api/generate', data=json.dumps(dict(model=MODEL, keep_alive=0)).encode(), headers={'Content-Type': 'application/json'}), timeout=120).read()
        except Exception as e:
            log('unload failed', e)
        g.release()
    res['seconds'] = time.monotonic() - t0; res['model'] = MODEL; p.write_text(json.dumps(res, indent=1)); log('names', s, 'done', res['seconds'])


def openalex_agree():
    """A place's name against its majority field and subfield: the review's label scorer is a kNN vote; here the check is
    whether the majority field / subfield string appears in, or shares a content word with, the name and sentence."""
    P = {int(k): v for k, v in json.loads((sd('openalex') / 'passages.json').read_text()).items()}; N = json.loads((sd('openalex') / 'names.json').read_text()); out = {}
    stop = set('and of the in for to on with a an studies research science sciences general'.split())
    for lv in TARGETS:
        hits = {'field': [], 'subfield': []}
        for x in P[lv]:
            labs = [l for l in x['labels'] or [] if l and l[0]]; r = N[str(lv)].get(str(x['id']))
            if not labs or not r:
                continue
            words = set(re.findall(r'[a-z]+', (r['name'] + ' ' + r['sentence']).lower())) - stop
            for k, i in (('field', 0), ('subfield', 1)):
                vals = [l[i] for l in labs if l[i]]; maj = max(set(vals), key=vals.count) if vals else None
                if maj:
                    hits[k].append(bool(words & (set(re.findall(r'[a-z]+', maj.lower())) - stop)))
        out[lv] = {k: dict(places=len(v), agree=round(100 * float(np.mean(v)), 1) if v else None) for k, v in hits.items()}
    (sd('openalex') / 'agree.json').write_text(json.dumps(out, indent=1)); print(out)


def sheets():
    """hunt-lab venv: 36 thumbnails per 150-level MONET place, from the pool (population rows below 19,344,847 in the
    104M row space, which C1 of the hunt-MONET plan proved to be the pool's rows in order)."""
    sys.path.insert(0, '/home/enjalot/code/latent-scope-3d/pipeline/src')
    from lsvoxel.monet_thumbs import MonetThumbStore
    from PIL import Image
    import io
    d = sd('monet') / 'sheets'; d.mkdir(exist_ok=True)
    z = np.load(J2 / 'monet' / 'complete.npz'); core = z['core-k150-s0']; lab10 = np.load(ROOT / 'h/h2/q10/monet/labels.npy', mmap_mode='r')
    rr = np.load('/data2/latent-basemap-research/universality-capacity-20261028/data/monet/roles/reference_clean.rows.u32.npy', mmap_mode='r')
    rows = np.asarray(rr).astype(np.int64); inpool = rows < 19344847; L = core[np.asarray(lab10)]; st = MonetThumbStore()
    sh = np.load('/data2/monet/pool-20m/prov_shard_idx.npy', mmap_mode='r'); lr = np.load('/data2/monet/pool-20m/prov_local_row.npy', mmap_mode='r'); rng = np.random.default_rng(SEED); rec = []
    for pid in np.unique(L[L >= 0]):
        cand = np.flatnonzero((L == pid) & inpool); pick = rows[np.sort(rng.choice(cand, min(36, len(cand)), replace=False))] if len(cand) else []
        im = Image.new('RGB', (6 * 98 + 2, 6 * 98 + 2), (20, 23, 31))
        for i, r in enumerate(pick):
            b = st.read(int(sh[r]), int(lr[r]))
            if b:
                t = Image.open(io.BytesIO(b)).convert('RGB'); w, h = t.size; s_ = min(w, h); t = t.crop(((w - s_) // 2, (h - s_) // 2, (w - s_) // 2 + s_, (h - s_) // 2 + s_)).resize((96, 96))
                im.paste(t, (2 + (i % 6) * 98, 2 + (i // 6) * 98))
        im.save(d / f'place-{int(pid)}.webp', quality=80); rec.append(dict(place=int(pid), rows=int((L == pid).sum()), in_pool=int(len(cand)), pictures=[int(x) for x in pick]))
    (d / 'sheets.json').write_text(json.dumps(rec)); print(len(rec), 'sheets')


def export(s):
    from experiments.ruler_20261109 import j2
    pl, par, lab10 = places(s); P = positions(s, 'working'); N = json.loads((sd(s) / 'names.json').read_text()) if (sd(s) / 'names.json').exists() else None
    z = np.load(J2 / s / 'complete.npz'); lf = ROOT / 'i' / 'i3w' / s / 'leaves-centroid.npy'; leaf = np.asarray(np.load(lf, mmap_mode='r')) if lf.exists() else None; out = []
    for lv in TARGETS:
        core = z[f'core-k{lv}-s0']; _, inv = np.unique(core[core >= 0], return_inverse=True); cmap = np.full(len(core), -1); cmap[core >= 0] = inv
        L = pl[lv]; o = np.argsort(L, kind='stable'); u, st = np.unique(L[o], return_index=True); st = np.r_[st, len(o)]
        for j, pid in enumerate(u):
            if pid < 0:
                continue
            mem = o[st[j]:st[j + 1]]; X = P[mem]; nm = (N or {}).get(str(lv), {}).get(str(pid), {})
            lv_ = None
            if leaf is not None:
                lu, lc = np.unique(leaf[mem], return_counts=True); tot = np.bincount(leaf[mem].astype(np.int64), minlength=int(lu.max()) + 1)
                lv_ = [[int(a), int(b)] for a, b in zip(lu, lc)][:5000]
            out.append(dict(id=int(pid), level=lv, parent=(int(par[pid]) if lv == 2048 and par[pid] >= 0 else None), name=nm.get('name'), sentence=nm.get('sentence'), rows=int(len(mem)),
                            core_centroids=[int(c) for c in np.flatnonzero(cmap == pid)], mean=[round(float(v), 4) for v in X.mean(0)],
                            extent=[[round(float(v), 4) for v in np.percentile(X, 2, 0)], [round(float(v), 4) for v in np.percentile(X, 98, 0)]], leaves=lv_))
    doc = dict(space=s, build={'minilm': 'k/builds/minilm-84m (c21-18-15)', 'monet': 'k/builds/monet-69m (c20-18-15)', 'openalex': 'Q19 flat 2^20 (18.27M)'}[s], positions='working build, population order',
               leaves='Q9 centroid leaves (i/i3w/<space>/leaves-centroid.npy): [leaf id, rows of this place in it]', core_centroids="Q10 centroid ids (j2.q10dir)", places=out)
    (sd(s) / 'places.json').write_text(json.dumps(doc, separators=(',', ':'))); log('export', s, len(out))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
