"""Descriptive routing exposure, using the exact request classifier arithmetic."""
from pathlib import Path
import numpy as np
import torch
from .io import read, write, bind, checked, load
from .models import parent_routes


@torch.no_grad()
def routing_exposure(mapping, inputs, panels, destination):
    """Count inclusive boundaries over unchanged query/train/reference universes.

    This is a census of the evaluated rows, not a conditional quality estimand.
    Only query routing outputs are retained; full-source arrays are not copied.
    """
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    assert mapping.config['mode']=='gated'
    counts={}
    for role,x in inputs:
        limits=[2000000,4000000] if role=='reference' else [len(x)]
        rows={n:dict(rows=n,boundary_rows=0,primary_parent_counts=[0]*16) for n in limits}
        query=[]
        for start in range(0,len(x),mapping.batch):
            m=min(mapping.batch,len(x)-start)
            buf=torch.zeros((mapping.batch,768),device=mapping.device)
            buf[:m]=torch.as_tensor(np.array(x[start:start+m],copy=True),device=mapping.device)
            ix,values,boundary=parent_routes(mapping.model.router,buf)
            ix=ix[:m].cpu().numpy();gap=(values[:m,0]-values[:m,1]).cpu().numpy();boundary=boundary[:m].cpu().numpy()
            for n,value in rows.items():
                take=max(0,min(m,n-start))
                value['boundary_rows']+=int(boundary[:take].sum())
                value['primary_parent_counts']=(np.asarray(value['primary_parent_counts'])+np.bincount(ix[:take,0],minlength=16)).tolist()
            if role=='query':query.append((ix,gap,boundary))
        for value in rows.values():value['boundary_fraction']=value['boundary_rows']/value['rows']
        counts[role]={str(k):v for k,v in rows.items()}
        if role=='query':
            ix=np.concatenate([v[0] for v in query]);gap=np.concatenate([v[1] for v in query]);boundary=np.concatenate([v[2] for v in query])
            np.savez_compressed(destination/'query-routing.npz',parents=ix,gap=gap,boundary=boundary)
            counts['query_panels']={name:dict(rows=hi-lo,boundary_rows=int(boundary[lo:hi].sum()),boundary_fraction=float(boundary[lo:hi].mean())) for name,(lo,hi) in panels.items()}
    result=dict(status='complete',counts=counts,query_routing=bind(destination/'query-routing.npz'),threshold_log3_float32=float(np.float32(np.log(3.0))),scope='Descriptive exact census of scored query panels and whole canonical training/reference prefixes; no conditional-quality or population-uncertainty claim. References retain their full universes; source stable-ID exclusions remain query-specific in quality scoring.')
    write(destination/'summary.json',result)
    return result


def verify_routing(root,roster,spec):
    """Post-run checks of saved routing masks, counts and unaffected queries."""
    root=Path(root);ds,arm=spec['dataset'],spec['arm'];base=root/'routing'/ds/arm
    report=read(base/'summary.json');q=np.load(checked(report['query_routing']))
    parents,gap,boundary=q['parents'],q['gap'],q['boundary']
    assert parents.shape==(6656,2) and gap.shape==boundary.shape==(6656,)
    assert np.isfinite(gap).all() and np.all(gap>=0)
    assert np.all((parents>=0)&(parents<16)) and np.all(parents[:,0]!=parents[:,1])
    assert np.all(parents[gap==0,0]<parents[gap==0,1])
    assert np.array_equal(boundary,gap<=np.float32(np.log(3.0)))
    for role in ['query','train','reference']:
        for value in report['counts'][role].values():
            assert sum(value['primary_parent_counts'])==value['rows']
            assert 0<=value['boundary_rows']<=value['rows']
            assert value['boundary_fraction']==value['boundary_rows']/value['rows']
    for name,(lo,hi) in roster['panels'].items():
        row=report['counts']['query_panels'][name]
        assert row['rows']==hi-lo and row['boundary_rows']==int(boundary[lo:hi].sum())
    hard=load(root/'coordinates'/ds/(arm+'__hard')/'query.npy')
    blend=load(root/'coordinates'/ds/(arm+'__blend')/'query.npy')
    assert np.array_equal(hard[~boundary],blend[~boundary])
    write(base/'audit.json',dict(status='pass',summary=bind(base/'summary.json'),unchanged_nonboundary_queries=int((~boundary).sum()),scope='Root-owned saved-mask/count/interior-coordinate checks after projection. No conditional-quality inference.'))
