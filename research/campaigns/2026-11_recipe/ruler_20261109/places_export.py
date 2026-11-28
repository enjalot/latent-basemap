"""Export for the "places" figure of the millions series: the 84.7M MiniLM working build (chain c21-18-15) summarized
by Q10's 169,349 centroids (one per 500 rows). Per centroid: mean map position of its rows, its mass, its EVoC place
at the ~150 target (J2's chosen core set, seed 0; none = between places) and its Leiden container (Q10, seed 0).
Per place and per container: share of the collection and three sample passages. Clean references only."""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.ruler_20261109.zoom_export import Full  # noqa: E402

ROOT = Path('/data2/latent-basemap-research/ruler-20261109'); OUT = ROOT / 'zoom' / 'places'; T1 = ROOT / 'g/t1-n6'


def main():
    OUT.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(20261118)
    pop = np.load(T1 / 'population-d2.u32.npy'); lab = np.load(ROOT / 'g/q10/minilm/labels.npy'); k = int(lab.max()) + 1; assert len(lab) == len(pop)
    Y = np.load(ROOT / 'j/minilm/maps/c21-18-15/layer.f32.npy', mmap_mode='r'); mass = np.bincount(lab, minlength=k).astype(np.float64); pos = np.zeros((k, 3))
    for a in range(0, len(pop), 1 << 23):
        y = np.asarray(Y[pop[a:a + (1 << 23)]], np.float64); l = lab[a:a + (1 << 23)]
        for j in range(3):
            pos[:, j] += np.bincount(l, weights=y[:, j], minlength=k)
    live = mass > 0; pos[live] /= mass[live, None]
    core = np.load(ROOT / 'j/j2/minilm/complete.npz')['core-k150-s0'].astype(np.int64); cont = np.load(ROOT / 'g/q10/minilm/leiden-k150-s0.npy').astype(np.int64)
    # frame: a cube around the mass-weighted bulk
    c = np.array([np.median(pos[live, j]) for j in range(3)]); h = float(np.quantile(np.abs(pos[live] - c).max(1), .999) * 1.05)
    xyz = np.clip((pos - c) / h, -1, 1); rec = np.zeros(k, dtype=[('p', '<u2', 3), ('a', 'u1'), ('b', 'u1'), ('m', '<u2')])
    rec['p'] = np.round((xyz + 1) / 2 * 65535); rec['a'] = np.where(core < 0, 255, core); rec['b'] = cont
    rec['m'] = np.minimum(65535, mass); rec = rec[live]; rec.tofile(OUT / 'places.bin')
    full = Full(); d2g = np.load(T1 / 'd2-global.i64.npy', mmap_mode='r'); order = np.argsort(lab, kind='stable'); start = np.searchsorted(lab[order], np.arange(k + 1))
    def summarize(group, n):
        out = []
        for g in range(n):
            cs = np.flatnonzero((group == g) & live)
            if not len(cs):
                out.append(None); continue
            m = mass[cs]; mean = (pos[cs] * m[:, None]).sum(0) / m.sum()
            near = cs[np.argsort(((pos[cs] - mean) ** 2).sum(1))[:3]]  # passages from the three centroids nearest the group's mean
            rows = [int(order[start[x] + rng.integers(0, start[x + 1] - start[x])]) for x in near]
            out.append(dict(share=float(m.sum() / mass.sum()), centroids=int(len(cs)), text=full.text(np.asarray(d2g)[pop[rows]])))
        return out
    meta = dict(centroids=int(live.sum()), rows=int(mass.sum()), record='8 bytes: u16 x,y,z in the frame cube; u8 place (255 = between places); u8 container; u16 rows (capped)',
                places=summarize(core, int(core.max()) + 1), containers=summarize(cont, int(cont.max()) + 1), between=float(mass[core < 0].sum() / mass.sum()))
    (OUT / 'places.json').write_text(json.dumps(meta)); print(meta['centroids'], len(meta['places']), len(meta['containers']), round(meta['between'], 3), flush=True)


if __name__ == '__main__':
    main()
