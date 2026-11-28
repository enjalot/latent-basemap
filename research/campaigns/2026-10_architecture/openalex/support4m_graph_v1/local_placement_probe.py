"""Separate a map's anchor geometry from its placement function on fixed training anchors.

This is a controlled landmark approximation, not a reproduction of the provider's
unknown reference identities. No query or evaluation reference is an anchor.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import numpy as np
from scipy.spatial import cKDTree

from common import ROOT, GIB, disk_guard, sha256, write_json
from gpu import GpuLease
from qualify_selection import load_qualified

ANCHORS = 291556
BUDGETS = [15, 30, 50, 100, 250, 500, 1000, 2000]
CHARTS = ['provider', 'uniform-4000000-2d', 'uniform-4000000-3d']


def folder(root):
    return root / 'research/local-fidelity-v1/placement'


def normalize(values):
    x = np.array(values, dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite source input')
    return x


def mean_place(similarity, nearest, coords):
    s = np.asarray(similarity[:, :10], dtype=np.float64)
    w = np.exp((s - s[:, :1]) / .01)
    w /= w.sum(axis=1, keepdims=True)
    return np.einsum('qk,qkd->qd', w, coords[nearest[:, :10]].astype(np.float64)).astype(np.float32)


def mode_place(similarity, nearest, coords, h):
    """Provider-inspired mode rule, generalized to 2D/3D; no jitter or clipping."""
    if not np.isfinite(h) or h <= 0:
        raise ValueError('Positive bandwidth required')
    s = np.asarray(similarity, dtype=np.float64)
    w = np.exp((s - s[:, :1]) / .05)
    w /= w.sum(axis=1, keepdims=True)
    y = coords[nearest].astype(np.float64)
    distance = np.square(y[:, :, None] - y[:, None, :]).sum(axis=-1)
    density = (w[:, :, None] * np.exp(-distance / (2*h*h))).sum(axis=1)
    center = y[np.arange(len(y)), density.argmax(axis=1)]
    for _ in range(3):
        weight = w * np.exp(-np.square(y-center[:, None]).sum(axis=-1) / (2*h*h))
        center = np.einsum('qk,qkd->qd', weight, y) / weight.sum(axis=1, keepdims=True)
    if not np.isfinite(center).all():
        raise ValueError('Nonfinite placement')
    return center.astype(np.float32)


def search(root):
    out = folder(root)
    if (out / 'search-complete.json').exists():
        raise ValueError('Search already complete')
    out.mkdir(parents=True, exist_ok=False)
    _, keep = load_qualified(root, verify_vectors=True)
    anchor_ids = np.array(keep[:ANCHORS])
    witnesses = np.array(keep[300000:300512])
    if np.any(anchor_ids < 260000) or len(np.unique(anchor_ids)) != ANCHORS:
        raise ValueError('Anchors overlap evaluation roles or each other')
    np.save(out / 'anchor_store_rows.u32.npy', anchor_ids)
    config = {'status': 'registered', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'anchor_rows': ANCHORS, 'anchor_selection': 'frozen qualified uniform training prefix',
              'not_provider_reference_ids': True, 'neighbor_k': 30, 'charts': CHARTS,
              'rules': ['direct', 'mean10_tau001', 'mode30_tau005_nojitter'],
              'mode_bandwidth': 'twice median nearest-other-anchor map spacing',
              'mode_iterations': 3, 'jitter': 0, 'clipping': False,
              'rmm_limit_bytes': 8000000000, 'whole_device_limit_bytes': 30000000000,
              'search_gate': {'mean_strict_at30': .995, 'p10': 1.},
              'search_audit_rows': '512 independent training candidates; no evaluation queries used for search tuning',
              'final_test_queries_used': False, 'code_sha256': sha256(Path(__file__)),
              'qualified_sha256': sha256(root/'qualified-selection/complete.json'),
              'anchor_ids_sha256': sha256(out/'anchor_store_rows.u32.npy')}
    write_json(out / 'contract.json', config)
    disk_guard(root, GIB)
    source = np.load(root/'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    x = normalize(source[anchor_ids])
    q = normalize(source[witnesses])
    started = time.monotonic()
    with GpuLease('openalex-local-placement-neighbors', root) as lease:
        import cupy as cp
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
        from cuvs.neighbors import cagra, brute_force
        limit = rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(), config['rmm_limit_bytes'])
        stat = rmm.mr.StatisticsResourceAdaptor(limit)
        rmm.mr.set_current_device_resource(stat)
        cp.cuda.set_allocator(rmm_cupy_allocator)
        data = cp.asarray(x)
        index = cagra.build(cagra.IndexParams(metric='sqeuclidean', intermediate_graph_degree=128,
            graph_degree=64, build_algo='nn_descent', nn_descent_niter=20), data)
        exact = brute_force.build(data, metric='inner_product')
        _, truth_raw = brute_force.search(exact, cp.asarray(q), 30)
        truth = cp.asnumpy(cp.asarray(truth_raw))
        for i in range(4):
            dots = np.einsum('nd,d->n', x, q[i], dtype=np.float64)
            boundary = np.partition(dots, -30)[-30]
            if dots[truth[i]].min() < boundary - 2e-6:
                raise ValueError('Source-neighbor truth disagrees with independent CPU check')
        def lookup(query, params):
            all_ids, all_scores = [], []
            for begin in range(0, len(query), 256):
                batch = cp.asarray(query[begin:begin+256])
                _, raw = cagra.search(params, index, batch, 128)
                ids = cp.asarray(raw).astype(cp.int64)
                ids.sort(axis=1)
                if bool(cp.any(ids >= ANCHORS)):
                    raise ValueError('Invalid anchor ID')
                score = cp.einsum('qkd,qd->qk', data[ids], batch)
                duplicate = cp.zeros(ids.shape, dtype=bool)
                duplicate[:, 1:] = ids[:, 1:] == ids[:, :-1]
                score[duplicate] = -cp.inf
                order = cp.argsort(-score, axis=1, kind='stable')[:, :30]
                selected = cp.take_along_axis(ids, order, axis=1)
                scores = cp.take_along_axis(score, order, axis=1)
                if not bool(cp.isfinite(scores).all()):
                    raise ValueError('Fewer than30 distinct neighbors')
                all_ids.append(cp.asnumpy(selected).astype(np.uint32))
                all_scores.append(cp.asnumpy(scores))
                lease.check()
            return np.concatenate(all_ids), np.concatenate(all_scores)
        attempts = []
        for itopk, width in [(256,4),(512,8),(1024,16)]:
            params = cagra.SearchParams(itopk_size=itopk, search_width=width, max_queries=256)
            found, _ = lookup(q, params)
            recall = np.array([len(set(a)&set(b))/30 for a,b in zip(found, truth)])
            attempts.append({'itopk':itopk,'width':width,'mean':float(recall.mean()),'p10':float(np.quantile(recall,.1)), 'minimum':float(recall.min())})
            write_json(out/'search-audits.json', attempts)
            if recall.mean() >= .995 and np.quantile(recall,.1) >= 1:
                break
        else:
            raise ValueError('Anchor search failed the fidelity gate')
        ids = np.lib.format.open_memmap(out/'nearest.u32.npy', mode='w+', dtype='<u4', shape=(255000,30))
        scores = np.lib.format.open_memmap(out/'cosine.f32.npy', mode='w+', dtype='<f4', shape=(255000,30))
        for begin in range(0, 255000, 8192):
            end = min(begin+8192,255000)
            found, cosine = lookup(normalize(source[begin:end]), params)
            ids[begin:end], scores[begin:end] = found, cosine
            write_json(out/'progress.json', {'stage':'placement-neighbors','rows':end,'total':255000,'seconds':time.monotonic()-started})
        ids.flush(); scores.flush()
        lease.check(force=True)
    write_json(out/'search-complete.json', {**config, 'status':'complete','seconds':time.monotonic()-started,
        'audits':attempts,'peak_device_bytes':lease.peak_bytes,
        'files':{name:sha256(out/name) for name in ['anchor_store_rows.u32.npy','nearest.u32.npy','cosine.f32.npy']}})


def project(root):
    import torch
    import native
    out = folder(root)
    search = json.loads((out/'search-complete.json').read_text())
    for name, digest in search['files'].items():
        if sha256(out/name) != digest:
            raise ValueError('Changed placement inputs')
    ids = np.load(out/'anchor_store_rows.u32.npy')
    source_ids = np.load(root/'candidate-pool/source_rows.u32.npy',mmap_mode='r')[ids]
    provider = np.load(root/'supplied-atlas/coordinates.f32.npy',mmap_mode='r')
    np.save(out/'provider-anchors.f32.npy',provider[source_ids])
    source = np.load(root/'candidate-pool/embeddings.f16.npy',mmap_mode='r')
    bindings = {'provider': {'coordinate_sha256':sha256(root/'supplied-atlas/coordinates.f32.npy'),'fit_membership':'unknown external teacher'}}
    with GpuLease('openalex-local-placement-anchor-coordinates',root):
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        for dim in [2,3]:
            fit = root/f'training/uniform-4000000/native-{dim}d'
            receipt = json.loads((fit/'complete.json').read_text())
            if sha256(fit/'model.pt') != receipt['files']['model.pt']['sha256']:
                raise ValueError('Changed model')
            saved = torch.load(fit/'model.pt',map_location='cpu',weights_only=False)
            model = native.make_model(dim).eval()
            model.load_state_dict(saved['model'])
            coordinates = np.empty((ANCHORS,dim),dtype=np.float32)
            with torch.inference_mode():
                for begin in range(0,ANCHORS,16384):
                    end=min(begin+16384,ANCHORS)
                    x=normalize(source[ids[begin:end]]).astype(np.float16).astype(np.float32)
                    coordinates[begin:end]=model(torch.from_numpy(x).cuda()).cpu().numpy()
            if not np.isfinite(coordinates).all():
                raise ValueError('Nonfinite anchor positions')
            endpoint=f'uniform-4000000-{dim}d'
            np.save(out/f'{endpoint}-anchors.f32.npy',coordinates)
            bindings[endpoint]={'fit_sha256':sha256(fit/'complete.json'),'model_sha256':sha256(fit/'model.pt')}
            del model
    write_json(out/'anchors-complete.json', {'status':'complete','bindings':bindings,
        'search_sha256':sha256(out/'search-complete.json'),
        'files':{e:sha256(out/f'{e}-anchors.f32.npy') for e in CHARTS}})


def score(root):
    from score_validation import load_endpoint, map_recall, query_metadata
    out=folder(root)
    receipt=json.loads((out/'anchors-complete.json').read_text())
    ids=np.load(out/'nearest.u32.npy',mmap_mode='r')
    similarity=np.load(out/'cosine.f32.npy',mmap_mode='r')
    truth=root/'validation/source-truth'
    truth_receipt=json.loads((truth/'complete.json').read_text())
    for name,info in truth_receipt['files'].items():
        if sha256(truth/name)!=info['sha256']:
            raise ValueError('Source truth changed')
    offsets=np.load(truth/'offsets.u64.npy'); source_ids=np.load(truth/'reference_indices.u32.npy');mass=np.load(truth/'mass.f64.npy')
    results={}
    metadata=query_metadata(root)
    per_query={}
    for chart in CHARTS:
        path=out/f'{chart}-anchors.f32.npy'
        if sha256(path)!=receipt['files'][chart]:
            raise ValueError('Anchor coordinates changed')
        anchors=np.load(path)
        spacing=cKDTree(anchors.astype(np.float64)).query(anchors.astype(np.float64),k=2,workers=4)[0][:,1]
        bandwidth=2*float(np.median(spacing))
        for rule in ['direct','mean10_tau001','mode30_tau005_nojitter']:
            if rule=='direct':
                points,_=load_endpoint(root,chart)
            else:
                points=np.empty((255000,anchors.shape[1]),dtype=np.float32)
                for begin in range(0,len(points),512):
                    end=min(begin+512,len(points))
                    if rule.startswith('mean'):
                        points[begin:end]=mean_place(similarity[begin:end],ids[begin:end],anchors)
                    else:
                        points[begin:end]=mode_place(similarity[begin:end],ids[begin:end],anchors,bandwidth)
            key=f'{chart}-{rule}'
            np.save(out/f'{key}-coordinates.f32.npy',points)
            values,ties=map_recall(points[:250000],points[250000:],offsets,source_ids,mass,15,BUDGETS)
            per_query[key]=values
            np.save(out/f'{key}-recall.f64.npy',values)
            macros={}
            for field in ['field','type','decade']:
                labels=np.array([row[field] or 'unknown' for row in metadata])
                groups=[values[labels==label].mean(axis=0) for label in np.unique(labels) if np.sum(labels==label)>=20]
                macros[field]=np.mean(groups,axis=0).tolist()
            results[key]={'recall':values.mean(axis=0).tolist(),'map_ties':ties,'bandwidth':bandwidth,
                          'cohort_macro':macros,
                          'unique_reference_positions':len(np.unique(points[:250000],axis=0)),
                          'coordinates_sha256':sha256(out/f'{key}-coordinates.f32.npy'),
                          'recall_sha256':sha256(out/f'{key}-recall.f64.npy')}
            print(json.dumps({'endpoint':key,'recall':results[key]['recall']}),flush=True)
    pairs=[(f'{chart}-direct',f'{chart}-{rule}') for chart in CHARTS[1:]
           for rule in ['mean10_tau001','mode30_tau005_nojitter']]
    delta=np.stack([per_query[b]-per_query[a] for a,b in pairs],axis=1)
    rng=np.random.default_rng(2026101509)
    boot=np.empty((10000,4))
    for begin in range(0,len(boot),100):
        draw=rng.integers(0,5000,(100,5000))
        boot[begin:begin+100]=delta[:,:,0][draw].mean(axis=1)
    contrasts=[]
    for i,(a,b) in enumerate(pairs):
        effect=delta[:,i].mean(axis=0)
        ci=np.quantile(boot[:,i],[.025/4,1-.025/4])
        macro_min=min(float(np.min(np.array(results[b]['cohort_macro'][f])-results[a]['cohort_macro'][f])) for f in ['field','type','decade'])
        wider_min=float(np.min(effect[[BUDGETS.index(250),BUDGETS.index(2000)]]))
        contrasts.append({'from':a,'to':b,'delta_by_budget':effect.tolist(),'B15_family95_ci':ci.tolist(),
            'minimum_cohort_macro_delta':macro_min,'minimum_B250_B2000_delta':wider_min,
            'practical_screen_passed':bool(effect[0]>=.01 and ci[0]>0 and wider_min>=-.005 and macro_min>=-.01),
            'guard_scope':'point-estimate retention guards; no confidence-bounded noninferiority'})
    write_json(out/'complete.json',{'status':'complete','budgets':BUDGETS,'results':results,'contrasts':contrasts,
        'uncertainty':'10000 paired query bootstraps;4 B15 contrasts; conditional on fitted weights',
        'anchor_receipt_sha256':sha256(out/'anchors-complete.json'),'truth_sha256':sha256(truth/'complete.json'),
        'final_test_queries_used':False,'limitations':['Uniform anchors, not provider year-balanced references',
        'Provider chart is an external teacher with unknown fitting membership',
        'Mode rule deliberately omits jitter/clipping; not exact provider reproduction',
        '3D is our extension of the placement rule','No new t-SNE fit; this isolates geometry versus placement']})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--stage',choices=['search','project','score'],required=True)
    a=p.parse_args()
    globals()[a.stage](a.root)
