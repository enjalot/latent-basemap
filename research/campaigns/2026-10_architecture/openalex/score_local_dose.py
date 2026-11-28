"""Paired fixed-support/fixed-update comparisons for the local-fidelity study."""
import json
import numpy as np
from common import ROOT, sha256, write_json
from score_validation import load_endpoint, map_recall, query_metadata
from local_placement_probe import BUDGETS


def run(root=ROOT):
    out=root/'research/local-fidelity-v1/dose'
    truth=root/'validation/source-truth'
    receipt=json.loads((truth/'complete.json').read_text())
    for name,info in receipt['files'].items():
        if sha256(truth/name)!=info['sha256']:
            raise ValueError('Source truth changed')
    offsets=np.load(truth/'offsets.u64.npy'); ids=np.load(truth/'reference_indices.u32.npy');mass=np.load(truth/'mass.f64.npy')
    endpoints=[f'uniform-{n}-{d}d' for n in [2000000,4000000] for d in [2,3]]+['dose30k-2d','dose30k-3d']
    results={}; arrays={}
    metadata=query_metadata(root)
    for endpoint in endpoints:
        if endpoint.startswith('dose'):
            saved=json.loads((out/endpoint/'complete.json').read_text())
            p=out/endpoint/'evaluation.f32.npy'
            if saved['status']!='complete' or sha256(p)!=saved['files'][p.name]:
                raise ValueError('Invalid continuation output')
            points=np.load(p)
        else:
            points,_=load_endpoint(root,endpoint)
        values,ties=map_recall(points[:250000],points[250000:],offsets,ids,mass,15,BUDGETS)
        arrays[endpoint]=values
        np.save(out/f'{endpoint}-recall.f64.npy',values)
        macros={}
        for field in ['field','type','decade']:
            labels=np.array([row[field] or 'unknown' for row in metadata])
            groups=[values[labels==label].mean(axis=0) for label in np.unique(labels) if np.sum(labels==label)>=20]
            macros[field]=np.mean(groups,axis=0).tolist()
        results[endpoint]={'recall':values.mean(axis=0).tolist(),'cohort_macro':macros,'map_ties':ties,
                           'recall_sha256':sha256(out/f'{endpoint}-recall.f64.npy')}
    pairs=[]
    for dim in [2,3]:
        pairs.extend([(f'uniform-2000000-{dim}d',f'dose30k-{dim}d','extra dose on fixed2M'),
                      (f'dose30k-{dim}d',f'uniform-4000000-{dim}d','2M versus4M at fixed30K updates')])
    rng=np.random.default_rng(2026101508)
    boot=np.empty((10000,len(pairs),3))
    columns=[BUDGETS.index(b) for b in [15,250,2000]]
    delta=np.stack([arrays[b][:,columns]-arrays[a][:,columns] for a,b,_ in pairs],axis=1)
    for begin in range(0,len(boot),100):
        draw=rng.integers(0,5000,(100,5000))
        boot[begin:begin+100]=delta[draw].mean(axis=1)
    contrasts=[]
    for p,(a,b,reason) in enumerate(pairs):
        for j,budget in enumerate([15,250,2000]):
            contrasts.append({'from':a,'to':b,'question':reason,'budget':budget,
                'delta':float(delta[:,p,j].mean()),'family95_ci':np.quantile(boot[:,p,j],[.025/12,1-.025/12]).tolist()})
    write_json(out/'comparison.json',{'status':'complete','budgets':BUDGETS,'results':results,'contrasts':contrasts,
        'source_k':15,'references':250000,'queries':5000,'primary':'B15; larger budgets are retention diagnostics',
        'final_test_queries_used':False,'uncertainty':'10000 paired query bootstrap;12 contrasts;conditional on one seed',
        'limitations':['This measures dose and support effects, not generalization across seeds',
        'Existing4M arm has the same total updates but a different support and pair trajectory',
        'No production promotion or full125M extrapolation']})
    print(json.dumps({'status':'complete','contrasts':contrasts}),flush=True)


if __name__=='__main__':
    run()
