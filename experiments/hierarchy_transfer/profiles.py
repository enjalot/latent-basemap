"""Fixed training-only geometry profiles with independently checked source neighbors."""
import os
from pathlib import Path
import time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import torch
from common import H, guard, read, write, sha, now
from gpu import Lease


def quantiles(a):
    a = np.asarray(a); a = a[np.isfinite(a)]
    return None if not len(a) else np.quantile(a, [0, .01, .1, .5, .9, .99, 1]).tolist()


def nearest(x, k, lease, folder):
    n = len(x); normalized = x.astype(np.float64); normalized /= np.linalg.norm(normalized, axis=1, keepdims=True)
    data = torch.as_tensor(normalized.astype(np.float32), device='cuda'); index = np.empty((n, k), np.int32); cosine = np.empty((n, k), np.float64)
    candidates = min(n-1, max(k+32, 96))
    for begin in range(0, n, 1024):
        lease.check(); end = min(begin+1024, n)
        scores = data[begin:end] @ data.T
        scores[torch.arange(end-begin, device='cuda'), torch.arange(begin, end, device='cuda')] = -torch.inf
        _, ix = torch.topk(scores, candidates, dim=1); ix = ix.cpu().numpy()
        for b in range(0, len(ix), 128):
            ids = ix[b:b+128]; q = normalized[begin+b:begin+b+len(ids)]
            dot = np.einsum('nd,nkd->nk', q, normalized[ids])
            order = np.lexsort((ids, -dot), axis=1)[:, :k]
            index[begin+b:begin+b+len(ids)] = np.take_along_axis(ids, order, axis=1)
            cosine[begin+b:begin+b+len(ids)] = np.take_along_axis(dot, order, axis=1)
        if begin % 8192 == 0: write(folder/'progress.json', {'status':'source_neighbor_search','utc':now(),'rows':end,'total':n})
    del data; torch.cuda.empty_cache()
    # Independent CPU FP64 exhaustive witnesses; account for boundary ties.
    witnesses = np.sort(np.random.default_rng(202610181410).choice(n, 64, replace=False)); recovery = []; distances = []
    for begin in range(0, len(witnesses), 8):
        lease.check(); w = witnesses[begin:begin+8]; oracle = normalized[w] @ normalized.T
        oracle[np.arange(len(w)), w] = -np.inf
        for q, row in zip(w, oracle):
            cutoff = np.partition(row, -k)[-k]; strict = np.flatnonzero(row > cutoff+1e-12)
            selected = index[q]; strict_found = np.isin(selected, strict).sum()
            boundary_found = np.sum(np.abs(row[selected]-cutoff) <= 1e-12)
            recovery.append((strict_found+min(boundary_found, k-len(strict)))/k)
            distances.append(float(np.max(np.abs(row[selected]-cosine[q]))))
    assert min(recovery) >= .98 and np.mean(recovery) >= .995, ('neighborqualification',min(recovery),np.mean(recovery))
    return index, cosine, {'rows': witnesses.tolist(), 'k': k, 'mean_recall': float(np.mean(recovery)),
        'minimum_recall': float(min(recovery)), 'max_cosine_discrepancy': max(distances),
        'candidate_count': candidates, 'truth': 'CPUFP64exhaustive,strict/tie-capacity credit',
        'all_pairs_search_FP32_TF32': False, 'rerank': 'FP64 normalized cosine'}


def spectrum(x):
    raw = x.astype(np.float64); raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    mean = raw.mean(0); covariance = raw.T @ raw / len(raw)-np.outer(mean, mean)
    ev = np.maximum(0, np.linalg.eigvalsh(covariance))[::-1]; p = ev/ev.sum()
    entropy = np.exp(-np.sum(p[p>0]*np.log(p[p>0])))
    return {'mean_direction_norm': float(np.linalg.norm(mean)), 'mean_random_pair_cosine_estimator': float((len(raw)*np.dot(mean, mean)-1)/(len(raw)-1)),
        'participation_rank': float(1/np.sum(p*p)), 'entropy_effective_rank': float(entropy),
        'variance_top1_top10_top50': [float(p[:k].sum()) for k in [1,10,50]],
        'components_for_90pct_variance': int(np.searchsorted(np.cumsum(p), .9)+1)}, ev


def metrics(x, nn, cos):
    n = len(x); distance = np.sqrt(np.maximum(0, 2-2*cos))
    incoming = np.bincount(nn[:, :15].ravel(), minlength=n).astype(float)
    sd = incoming.std(); skew = np.mean(((incoming-incoming.mean())/sd)**3) if sd else 0.
    pair = np.sum(x*np.roll(x, 7919, axis=0), axis=1); random_d = np.sqrt(np.maximum(0, 2-2*pair))
    # Finite-sample estimates, not asserted true manifold dimensions.
    eligible = (distance[:, 0] > 1e-7) & (distance[:, 1] > distance[:, 0]+1e-9)
    logratio = np.log(distance[eligible, 1]/distance[eligible, 0]); twonn_mle = len(logratio)/logratio.sum() if len(logratio) else None
    lids = {}
    for k in [10, 30, 50]:
        d = distance[:, :k]; valid = (d[:,0]>1e-7) & (d[:,-1]>d[:,0]+1e-9)
        sums = np.sum(np.log(d[valid,-1,None]/d[valid,:-1]), axis=1)
        estimates = (k-2)/np.maximum(sums, 1e-15)
        lids[str(k)] = {'valid_rows': int(valid.sum()), 'quantiles': quantiles(estimates)}
    graph = csr_matrix((np.ones(n*15, np.uint8), nn[:, :15].ravel(), np.arange(0,(n+1)*15,15)),shape=(n,n))
    ncomponents, components = connected_components(graph, directed=False)
    mutual = graph.multiply(graph.T).nnz/graph.nnz
    return {'distance_quantiles_k1': quantiles(distance[:,0]), 'distance_quantiles_k15': quantiles(distance[:,14]),
        'distance_quantiles_k50': quantiles(distance[:,49]), 'random_distance_quantiles': quantiles(random_d),
        'contrast_median_random_over_k15': float(np.median(random_d)/np.median(distance[:,14])),
        'density_radius15_p90_over_p10': float(np.quantile(distance[:,14],.9)/max(np.quantile(distance[:,14],.1),1e-15)),
        'hubness_k15': {'incoming_quantiles': quantiles(incoming), 'skewness': float(skew),
            'top1pct_edge_share': float(np.sort(incoming)[-max(1,n//100):].sum()/incoming.sum()), 'zero_indegree_fraction': float(np.mean(incoming==0))},
        'twonn_untrimmed_MLE': None if twonn_mle is None else float(twonn_mle), 'twonn_eligible_rows': int(eligible.sum()),
        'local_dimension_bias_corrected_MLE': lids, 'k15_connected_components': int(ncomponents),
        'largest_component_fraction': float(np.bincount(components).max()/n), 'k15_mutual_edge_fraction': float(mutual)}, distance


def run():
    out = Path(os.environ['TRANSFER_OUT']); tick = time.monotonic(); intent = read(H/'profiles-intent-v1.json'); write(out/'intent.json',intent)
    panels = H/'training-panels-v1'; rows = intent['rows']; records = []
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    for name in intent['panels']:
        while not (panels/name/'complete.json').exists():
            guard()
            if (panels/'terminal.json').exists(): assert read(panels/'terminal.json')['status']=='complete'
            write(out/'progress.json',{'status':'waiting_for_training_panel','utc':now(),'name':name})
            time.sleep(5)
        with Lease('hierarchy-transfer-space-profiles') as lease:
            torch.cuda.set_per_process_memory_fraction(.8)
            lease.check(); folder = out/name; folder.mkdir(); receipt = read(panels/name/'complete.json')
            assert receipt['status']=='complete'
            path = panels/name/'vectors.f32.npy'; assert sha(path)==receipt['files'][path.name]
            x = np.array(np.load(path,mmap_mode='r')[:rows],np.float32)
            n0=time.monotonic(); nn,cos,qualified=nearest(x,50,lease,folder)
            np.save(folder/'neighbors.i32.npy',nn);np.save(folder/'cosine.f64.npy',cos)
            features,distances=metrics(x,nn,cos); spec,eigenvalues=spectrum(x)
            np.save(folder/'covariance-eigenvalues.f64.npy',eigenvalues)
            result={'status':'complete','utc':now(),'name':name,'rows':len(x),'dimension':x.shape[1],
                'training_receipt_sha256':sha(panels/name/'complete.json'),'source_neighbor_qualification':qualified,
                'spectrum':spec,**features,'seconds':time.monotonic()-n0,
                'files':{p.name:sha(p) for p in folder.glob('*.npy')},
                'interpretation':'Training sample descriptors at fixedN; not causal effects or certified intrinsic dimensions.'}
            write(folder/'complete.json',result);records.append(result)
            write(out/'progress.json',{'status':'profiling','utc':now(),'completed':len(records),'total':len(intent['panels'])})
            print({'completed':name,'seconds':result['seconds'],'rank':spec['participation_rank']},flush=True)
    write(out/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'profiles':records,
        'map_quality_computed':False,'heldout_outcomes_opened':False})


if __name__=='__main__':run()
