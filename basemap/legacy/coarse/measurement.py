"""Existing-map projection and exposure metadata for a path-bound roster."""
from pathlib import Path
import time
import numpy as np
from .io import read,write,bind,checked,load,clean
from .models import global_checkpoint,forward_global
from .scoring import score_coordinates,metric_matrix,METRICS

def item_for(roster,spec):return next(m for m in roster['maps'] if (m['dataset'],m['arm'])==(spec['dataset'],spec['arm']))
def coordinate_paths(root,item):
    if item['kind']=='coordinates':return {k:Path(v['path']) for k,v in item['coordinates'].items()}
    return {role:Path(root)/'coordinates'/item['dataset']/item['arm']/(role+'.npy') for role in ['query','train','reference']}

def project_global(root,roster,spec):
    item=item_for(roster,spec);data=roster['data'][spec['dataset']];out=Path(root)/'coordinates'/item['dataset']/item['arm'];out.mkdir(parents=True,exist_ok=True)
    model,meta=global_checkpoint(checked(item['model']),'cpu')
    assert meta['dimension']==item['dimension'] and meta['input_dim']==768
    q=np.load(data['query_pack']['path']);paths=coordinate_paths(root,item);timing={}
    for role,x in [('query',q['vectors']),('reference',load(data['source_reference']))]:
        tick=time.monotonic();dest=np.lib.format.open_memmap(paths[role],mode='w+',dtype=np.float32,shape=(len(x),meta['dimension']))
        for first in range(0,len(x),65536):
            dest[first:first+65536]=forward_global(model,x[first:first+65536],input_policy=item['input_policy'])
            write(out/'progress.json',dict(role=role,rows=min(first+65536,len(x)),total=len(x),seconds=time.monotonic()-tick))
        dest.flush();del dest;timing[role]=dict(rows=len(x),seconds=time.monotonic()-tick)
    write(out/'manifest.json',dict(model=item['model'],metadata=meta,input_policy=item['input_policy'],coordinates={k:bind(paths[k]) for k in ['query','reference']},timing=timing,device='cpu',batch=4096))

def exposure(root,roster,spec):
    ds=spec['dataset'];data=roster['data'][ds];q=np.load(checked(data['query_pack']));comps=load(data['components']);refs=load(data['reference_ids']);rrows=load(data['reference_source_rows'])[:4000000]
    assert np.array_equal(q['families'],comps[q['source_rows']])
    records={}
    for m in [m for m in roster['maps'] if m['dataset']==ds]:
        tid=load(m['training_ids']);trows=load(m['training_source_rows']);assert len(tid)==len(trows)==m['support']
        tf=np.unique(comps[trows]);qid=np.isin(q['ids'],tid);qfamily=np.isin(q['families'],tf)
        rid=np.isin(refs,tid);rfamily=np.isin(comps[rrows],tf)
        records[m['arm']]=dict(certified=True,training_rows=len(tid),development_training_ids=int(qid[:4096].sum()),development_training_families=int(qfamily[:4096].sum()),all_query_training_id_mask=qid.tolist(),all_query_training_family_mask=qfamily.tolist(),reference_training_ids={str(n):int(rid[:n].sum()) for n in [2000000,4000000]},reference_training_families={str(n):int(rfamily[:n].sum()) for n in [2000000,4000000]},eligible_for_common_target=bool(m['selectable'] and not qid[:4096].any() and not qfamily[:4096].any()))
    write(Path(root)/'verification'/f'exposure-{ds}.json',dict(dataset=ds,records=records,scope='Only registered training IDs/selectors and reference prefixes. Family component metadata indexed at those permitted selectors; no protected vectors or queries.'))

def score(root,roster,spec):
    item=item_for(roster,spec);data=roster['data'][spec['dataset']];n=spec['references'];paths=coordinate_paths(root,item)
    from .protocol import load_truth
    q=np.load(data['query_pack']['path']);ri=np.asarray(load(data['reference_ids'])[:n],np.int64)
    truth=load_truth(data['truth_dirs'][str(n)])
    arrays,dispatch=score_coordinates(load(paths['query']),load(paths['reference'])[:n],q['ids'],ri,truth)
    arrays['query_families']=q['families'];out=Path(root)/'scores'/item['dataset']/f'{item["arm"]}-{n}';out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'per-query.npz',**arrays)
    groups={}
    for panel,(a,b) in roster['panels'].items():
        iv=np.sort(arrays['inverse90_fraction'][a:b]);ix=np.ceil(np.array([.5,.95])*len(iv)).astype(int)-1
        groups[panel]=dict(rows=b-a,metrics=dict(zip(METRICS,metric_matrix(arrays)[a:b].mean(0))),inverse90_fraction_median_p95=iv[ix].tolist(),inverse90_unreachable=int(np.isposinf(iv).sum()))
    write(out/'summary.json',clean(dict(spec=spec,groups=groups,coordinates={k:bind(paths[k]) for k in ['query','reference']},profile=bind(out/'per-query.npz'),dispatch=dispatch)))
