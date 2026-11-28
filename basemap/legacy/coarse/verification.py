"""Post-run artifact, exhaustive-rank and request replay witnesses."""
from pathlib import Path
import time
import numpy as np
from .io import read,write,bind,checked,load,clean,sha
from .protocol import _map_distance,load_truth
from .measurement import item_for,coordinate_paths
from .models import global_checkpoint,forward_global

def verify_measurement(root,roster,spec):
    root=Path(root);item=item_for(roster,spec);data=roster['data'][spec['dataset']];paths=coordinate_paths(root,item)
    q=np.load(checked(data['query_pack']));ri=np.asarray(load(data['reference_ids'])[:4000000],np.int64)
    qm=load(paths['query']);rm=load(paths['reference']);assert qm.shape==(6656,item['dimension']) and rm.shape==(4000000,item['dimension'])
    for z in [qm,rm]:
        assert z.dtype==np.float32
        for first in range(0,len(z),65536):assert np.isfinite(z[first:first+65536]).all()
    if item['kind']=='coordinates':
        for role in ['query','reference']:checked(item['coordinates'][role])
    else:checked(item['model'])
    out=root/'verification'/item['dataset']/item['arm'];out.mkdir(parents=True,exist_ok=True)
    a=np.load(root/'scores'/item['dataset']/f'{item["arm"]}-4000000'/'per-query.npz')
    witness=[];order=np.argsort(ri);sortedids=ri[order]
    for i in [0,1024,2048,3072]:
        d=_map_distance(qm[i],rm);eligible=ri!=q['ids'][i];lo,hi=a['truth_offsets'][i:i+2];ids=a['truth_ids'][lo:hi]
        positions=order[np.searchsorted(sortedids,ids)];thresholds=d[positions]
        strict=np.array([np.count_nonzero(eligible&(d<t)) for t in thresholds],np.int64);ties=np.array([np.count_nonzero(eligible&(d==t)) for t in thresholds],np.int64)
        assert np.array_equal(strict,a['rank_strictly_closer'][lo:hi]) and np.array_equal(ties,a['rank_tie_count'][lo:hi])
        top=np.lexsort((ri,d));top=top[eligible[top]][:15]
        assert np.array_equal(ri[top],a['map_top15_reference_ids'][i]) and np.array_equal(d[top],a['map_top15_distance_squared'][i])
        w=a['truth_weights'][lo:hi];recovered=np.array([np.sum(w*np.clip((b-strict)/ties,0,1))/15 for b in a['actual_budget'][i]])
        assert np.allclose(recovered[:6],a['recall'][i],rtol=0,atol=1e-14)
        assert abs(1-recovered[6]-a['tail10'][i])<1e-14
        inv=int(a['inverse90'][i]);mass=lambda b:np.sum(w*np.clip((b-strict)/ties,0,1))
        assert mass(inv)>=13.5 and (inv==0 or mass(inv-1)<13.5)
        witness.append(dict(query_position=i,truth_neighbors=len(ids),rank_ties_and_top15_exact=True,all_budgets_and_inverse90_pass=True))
    inherited=[]
    for n in [2000000,4000000]:
        arr=np.load(root/'scores'/item['dataset']/f'{item["arm"]}-{n}'/'per-query.npz')
        idx=np.argsort(arr['actual_budget'],axis=1);vals=np.c_[arr['recall'],arr['recall10']]
        assert np.all(np.diff(np.take_along_axis(vals,idx,axis=1),axis=1)>=-1e-14)
        assert np.allclose(1-arr['recall10'],arr['tail10'],rtol=0,atol=0)
        if str(n) in spec.get('inherited_profiles',{}):
            old=np.load(spec['inherited_profiles'][str(n)]);assert np.array_equal(old['query_ids'],arr['query_ids'])
            err=float(np.max(np.abs(old['recall']-arr['recall'])))
            assert err<1e-12,err;inherited.append(dict(references=n,max_abs_recall_error=err,source=bind(spec['inherited_profiles'][str(n)])))
    replay=None
    if item['kind']=='global':
        model,_=global_checkpoint(item['model']['path'],'cpu');base=np.asarray(roster['replay_calibration_positions']);errors=[]
        for ix in [base,base[::-1],np.array([5633,5632,5633])]+[np.array([i]) for i in base]:
            actual=forward_global(model,q['vectors'][ix],input_policy=item['input_policy']);expected=qm[ix]
            err=float(np.max(np.abs(actual.astype(np.float64)-expected)));errors.append(err)
            assert np.allclose(actual,expected,**roster['replay_tolerance']),err
        replay=dict(calibration_positions=base.tolist(),max_abs_error=max(errors),tolerance=roster['replay_tolerance'],comparisons=len(errors),status='pass')
    write(out/'measurement-audit.json',dict(status='pass',dataset=item['dataset'],arm=item['arm'],coordinate_bindings={k:bind(paths[k]) for k in ['query','reference']},rank_witnesses=witness,inherited_six_budget_profiles=inherited,global_cpu_replay=replay))

def authenticate_measurement(root,roster,spec):
    bindings=[]
    for data in roster['data'].values():
        for key in ['query_pack','source_train','training_ids','source_reference','reference_ids','components','reference_source_rows','train_source_rows']:
            checked(data[key]);bindings.append(data[key])
    audits=[]
    for m in roster['maps']:
        for key in ['training_ids','training_source_rows']:
            checked(m[key]);bindings.append(m[key])
        if m['kind']=='global':checked(m['model']);bindings.append(m['model'])
        p=Path(root)/'verification'/m['dataset']/m['arm']/'measurement-audit.json';a=read(p);assert a['status']=='pass';audits.append(bind(p))
    import os,torch
    from threadpoolctl import threadpool_info
    pools=threadpool_info();assert all(p['num_threads']==1 for p in pools)
    assert os.getpriority(os.PRIO_PROCESS,0)==19 and len(os.sched_getaffinity(0))<=8
    assert not torch.cuda.is_initialized(), 'M1 is CPU only'
    write(Path(root)/'verification/measurement-final-audit.json',dict(status='pass',input_bindings=bindings,map_audits=audits,maps=len(audits),rank_witnesses=4*len(audits),threadpools=pools,nice=os.getpriority(os.PRIO_PROCESS,0),affinity=sorted(os.sched_getaffinity(0)),cuda_initialized=torch.cuda.is_initialized(),scope='Root implementation witnesses after numerical outcomes; no independent scientific replication.'))
