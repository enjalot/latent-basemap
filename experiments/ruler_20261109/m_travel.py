"""How far points sit from their container on each map of the hunt MONET compute (m/hunt-monet).
travel = distance from a point's map position to its container's center (coordinate-wise median of members), in units of
the median spacing between neighboring container centers on that map; home = share of points whose own container center
is the nearest center on the map; spread = a container's median member distance over its own nearest-center spacing."""
import json, numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
M = Path('/data2/latent-basemap-research/ruler-20261109/m/hunt-monet')
rows = np.load(M / 'rows.npy'); maps = {'head': np.asarray(np.load('/data2/hunt-lab/scale/monet-19m/coords3d.f32.npy', mmap_mode='r')[rows], np.float64),
                                         'chain': np.load(M / 'map/coords3d.f32.npy').astype(np.float64)}
labs = {'emeans150': np.load(M / 'labels-emeans150.i32.npy'), 'leiden150': np.load(M / 'labels-l1.i32.npy'), 'leiden2048': np.load(M / 'labels-l2.i32.npy')}
out = dict(definition=__doc__, rows=int(len(rows)), cells={})
for mn, Y in maps.items():
    assert len(Y) == len(rows)
    for ln, lab in labs.items():
        k = int(lab.max()) + 1; order = np.argsort(lab, kind='stable'); start = np.searchsorted(lab[order], np.arange(k + 1))
        C = np.stack([np.median(Y[order[start[c]:start[c + 1]]], axis=0) if start[c + 1] > start[c] else np.full(3, 1e9) for c in range(k)])
        live = start[1:] > start[:-1]; tree = cKDTree(C[live]); ids = np.flatnonzero(live)
        gap = tree.query(C[live], k=2)[0][:, 1]; unit = float(np.median(gap)); gapc = np.zeros(k); gapc[ids] = gap
        d = np.linalg.norm(Y - C[lab], axis=1); near = ids[tree.query(Y, k=1, workers=8)[1]]; home = near == lab
        per = []
        for c in ids:
            m = order[start[c]:start[c + 1]]; per.append(dict(id=int(c), rows=int(len(m)), travel_median=float(np.median(d[m]) / unit), spread=float(np.median(d[m]) / gapc[c]), home=float(home[m].mean())))
        t = d / unit
        out['cells'][f'{mn}/{ln}'] = dict(containers=int(live.sum()), spacing_unit=unit, travel_median=float(np.median(t)), travel_p90=float(np.quantile(t, .9)), beyond_one_spacing=float((t > 1).mean()),
                                         home=float(home.mean()), spread_median=float(np.median([p['spread'] for p in per])), home_worst_decile=float(np.quantile([p['home'] for p in per], .1)), per_container=per)
        print(mn, ln, {k_: round(v, 3) for k_, v in out['cells'][f'{mn}/{ln}'].items() if isinstance(v, float)}, flush=True)
(M / 'scores' / 'travel.json').write_text(json.dumps(out))
