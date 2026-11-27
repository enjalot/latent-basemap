"""Part K: adopt J1's chains as the working builds. Writes k/builds/<name>/build.json and a client folder whose
positions are the chain's finest-level positions (codes, codebook and float16 vectors are the existing files, linked;
MONET gets I1's named pq64 codes). Nothing is recomputed for the population: the layers are J1's, read in place."""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109'); K = ROOT / 'k' / 'builds'

SPEC = dict(
    minilm=dict(name='minilm-84m', rows=84674573, dim=384, chain='c21-18-15', finest=2097152, old_client=ROOT / 'g/t1-n6/client-k21', lookup='pq32 shortlist of 50, float16 rerank (d50)',
                network=ROOT / 'g/t2/minilm/fits/minilm-n6000000-w2048-d3-s42/model-u650874.pt', top15=ROOT / 'g/t1/top15-k21.i32.npy', population=ROOT / 'g/t1/population-d2.u32.npy',
                levels={21: '/data/latent-basemap/ruler-20261109-overflow/d/d2-k2097152/centroids.npy', 18: '/data/latent-basemap/ruler-20261109-overflow/d/d2-k262144/centroids.npy'},
                flat_layer=ROOT / 'g/t1-n6/layer-k21.f32.npy'),
    monet=dict(name='monet-69m', rows=69722800, dim=768, chain='c20-18-15', finest=1048576, old_client=ROOT / 'h/h2/client-k20', lookup='pq64 shortlist of 50, float16 rerank (pq64-d50, I1)',
               network=ROOT / 'h/h2/monet/fits/monet-n6000000-w2048-d3-s42/model-u650874.pt', top15=ROOT / 'h/h2/top15-k20.i32.npy', population=None,
               levels={20: str(ROOT / 'h/h2/centroids-20/centroids.npy'), 18: str(ROOT / 'h/h2/centroids-18/centroids.npy')}, flat_layer=ROOT / 'h/h2/layer-k20.f32.npy'),
)


def main():
    import faiss
    from experiments.ruler_20261109 import j as J
    for s, sp in SPEC.items():
        out = K / sp['name']; cl = out / 'client'; cl.mkdir(parents=True, exist_ok=True)
        z = np.load(ROOT / 'j' / s / 'worlds' / f"{sp['chain']}.npz"); W = z['W']; assert W.shape == (sp['finest'], 3) and np.isfinite(W).all()
        W.astype(np.float32).tofile(cl / 'positions.f32')
        if s == 'minilm':
            for f in ('codes.u8', 'codebook.f32'):
                if not (cl / f).exists():
                    os.symlink(sp['old_client'] / f, cl / f)
            code = 'pq32'
        else:  # I1's named lookup needs 64-byte codes
            ix = faiss.read_index(str(ROOT / 'i/i1/pq64.faiss')); V = J.centroids('monet', 20); ix.sa_encode(V).tofile(cl / 'codes.u8')
            faiss.vector_to_array(ix.pq.centroids).astype(np.float32).tofile(cl / 'codebook.f32'); code = 'pq64'
        if not (cl / 'vectors.f16').exists():
            os.symlink((sp['old_client'] / 'vectors.f16').resolve(), cl / 'vectors.f16')
        sizes = {f.name: f.stat().st_size for f in cl.iterdir() if f.name != 'index.json'}
        meta = dict(centroids=sp['finest'], dim=sp['dim'], code=code, positions='float32 x 3, row = centroid id (chain ' + sp['chain'] + ')',
                    vectors=f"float16 x {sp['dim']} per centroid, range-readable", placement='micro_source10, 15 nearest centroids, radius .45 x nearest-centroid gap', lookup=sp['lookup'])
        (cl / 'index.json').write_text(json.dumps(meta, indent=1))
        rec = dict(name=sp['name'], adopted=time.strftime('%Y-%m-%d'), rows=sp['rows'], design=dict(
            top='network (6M-row fit) positions the 32,768 coarsest centroids', chain=sp['chain'], rule='each finer centroid against its 15 nearest centroids of the next coarser level, micro_source10, radius .45',
            points='each row against its exact 15 nearest finest centroids, from saved ids', lookup=sp['lookup'], leaves="Q9 centroid leaves", containers='Leiden over centroids (Q10)'),
            files=dict(layer=str(ROOT / 'j' / s / 'maps' / sp['chain'] / 'layer.f32.npy'), worlds=str(ROOT / 'j' / s / 'worlds' / f"{sp['chain']}.npz"), top15_ids=str(sp['top15']), population=str(sp['population']) if sp['population'] else 'h2.Pop (Q4 role order)',
                       network_model=str(sp['network']), centroid_levels=sp['levels'], client=str(cl), replaced_flat_layer=str(sp['flat_layer'])),
            client_bytes=dict(file=sum(v for k, v in sizes.items() if k != 'vectors.f16'), vectors_f16=sizes['vectors.f16'], per_query_fetch=50 * sp['dim'] * 2, parts=sizes),
            records='latent-labs/research/campaigns/basemap-ruler-20261109/j1-learning.md, g10-report.md, k1-learning.md')
        (out / 'build.json').write_text(json.dumps(rec, indent=1)); print(json.dumps(rec['client_bytes']), flush=True)


if __name__ == '__main__':
    main()
