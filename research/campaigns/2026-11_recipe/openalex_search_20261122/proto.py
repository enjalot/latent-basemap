"""S5 prototype: a small LAN search-and-map service (env). Typed queries go to the encoder (CPU) plus Lance; clicking a
paper asks for its neighbours with no encoder call. Static page and the 2M-work point sample from OUT/proto/.

  python proto.py [port]      serves http://gsv.local:<port>/ (default 8811), LAN only
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

from common import OUT, TABLE, N, log

P = OUT / 'proto'; HERE = Path(__file__).parent
ST = {}


def setup():
    import lance, torch
    torch.set_num_threads(int(os.environ.get('PROTO_THREADS', '4'))); from s2 import load
    ST['m'], _ = load(); ST['ds'] = lance.dataset(str(TABLE)); ST['xy'] = np.load(OUT / 's5' / 'map2d' / 'layer-k20.f32.npy', mmap_mode='r')
    ST['names'] = json.loads((OUT / 's3' / 'label-names.json').read_text()); ST['frame'] = json.loads((P / 'sample.json').read_text())
    l1 = OUT / 's5b' / 'l1-L-skel-cos-p1q0.rows.npy'; ST['l1'] = np.load(l1, mmap_mode='r') if l1.exists() else None
    lj = OUT / 's5b' / 'l1-L-skel-cos-p1q0.labels.json'; ST['signs'] = [x['sign'] for x in json.loads(lj.read_text())] if lj.exists() else None
    ST['nprobes'], ST['refine'] = int(os.environ.get('PROTO_NPROBES', '32')), int(os.environ.get('PROTO_REFINE', '20'))


def _rows(t, ms):
    f3 = ST['frame']['frame3d']; f2 = ST['frame']['frame2d']; i = t['i'].to_numpy(); xy = np.asarray(ST['xy'][np.sort(i)], np.float32)[np.argsort(np.argsort(i))]
    out = []; d = t.to_pydict()
    for j in range(len(i)):
        p3 = (np.array([d['x'][j], d['y'][j], d['z'][j]]) - f3['center']) / f3['scale']; p2 = (xy[j] - f2['center']) / f2['scale']
        out.append(dict(i=int(i[j]), title=d['title'][j], year=d['year'][j], field=d['field'][j], subfield=d['subfield'][j], topic=d['topic'][j], doi=d['doi'][j],
                        p3=[round(float(v), 4) for v in p3], p2=[round(float(v), 4) for v in p2], dist=round(float(d['_distance'][j]), 4) if '_distance' in d else None))
    cl = None
    if ST['l1'] is not None:
        c, n = np.unique(np.asarray(ST['l1'][np.sort(i)]), return_counts=True); o = np.argsort(-n)[:8]; cl = [dict(container=int(c[k]), sign=ST['signs'][c[k]] if ST['signs'] else None, results=int(n[k])) for k in o]
    return dict(results=out, clusters=cl, ms=ms)


def _search(v, k, field, subfield):
    esc = lambda s: s.replace("'", "''"); fl = ' AND '.join([f"field = '{esc(field)}'"] * bool(field) + [f"subfield = '{esc(subfield)}'"] * bool(subfield)) or None
    return ST['ds'].scanner(columns=['i', 'title', 'year', 'field', 'subfield', 'topic', 'doi', 'x', 'y', 'z'], filter=fl, prefilter=fl is not None,
                            nearest=dict(column='vector', q=v, k=k, nprobes=ST['nprobes'], refine_factor=ST['refine'])).to_table()


def app():
    from fastapi import FastAPI
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
    from s2 import enc
    a = FastAPI(); setup()

    @a.get('/')
    def index():
        return FileResponse(HERE / 'proto.html')

    @a.get('/api/meta')
    def meta():
        return dict(fields=[s for s in ST['names']['field'] if s], subfields=[s for s in ST['names']['subfield'] if s], n=N, sample=ST['frame'], field_codes=ST['names']['field'])

    @a.get('/api/search')
    def search(q: str, k: int = 50, field: str = '', subfield: str = ''):
        t0 = time.perf_counter(); v = enc(ST['m'], [q])[0]; t1 = time.perf_counter(); t = _search(v, min(k, 200), field, subfield); t2 = time.perf_counter()
        return JSONResponse(_rows(t, dict(encode=round(1000 * (t1 - t0), 1), search=round(1000 * (t2 - t1), 1))))

    @a.get('/api/neighbors')
    def neighbors(i: int, k: int = 50, field: str = '', subfield: str = ''):
        t0 = time.perf_counter(); r = ST['ds'].take([i], columns=['vector']); v = np.asarray(r['vector'][0].values.to_numpy(zero_copy_only=False), np.float32)
        t = _search(v, min(k, 200), field, subfield); t1 = time.perf_counter(); return JSONResponse(_rows(t, dict(encode=0, search=round(1000 * (t1 - t0), 1))))

    a.mount('/sample', StaticFiles(directory=str(P)), name='sample'); return a


if __name__ == '__main__':
    import uvicorn
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8811; uvicorn.run(app(), host='0.0.0.0', port=port, log_level='warning')
