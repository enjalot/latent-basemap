"""Prospective graph timing repair: separate constant startup from repeated work."""
from .hierarchy_atlas import *
from . import hierarchy_atlas as parent
REG=ROOT/'registrations/hierarchy-atlas-graph-execution-v2.json'

def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r

def support(ds):
    return parent.support(ds)

def graphs(ds):
    start=time.monotonic();r=registry();s,role,x=support(ds);out=directory(ds)
    prepared=read(out/'prepare.json');assert sha_bytes(x)==prepared['support_sha256']
    router=dict(np.load(checked(prepared['router'])));owner=router['training_owner']
    ids=np.asarray(role.ids);t=time.monotonic()
    pilot_i,pilot_d=mathcore.nearest(x[:256],x,ids[:256],ids)
    cold=time.monotonic()-t
    t=time.monotonic();warm_i,warm_d=mathcore.nearest(x[:256],x,ids[:256],ids)
    pilot=time.monotonic()-t
    assert np.array_equal(pilot_i,warm_i) and np.array_equal(pilot_d,warm_d)
    forecast=4*pilot*N/256*1.5+120
    immutable(out/'graph-cost-admission.json',dict(status='admitted' if forecast<1200-(time.monotonic()-start) else 'resource_limited',
        registration=bind(REG),cold_first_call_seconds=cold,warm_repeated_call_seconds=pilot,calibration_replay_exact=True,pilot_seconds=pilot,forecast_remaining_seconds=forecast,created_utc=now()))
    assert forecast<1200-(time.monotonic()-start),'Exact graph forecast exceeds bounded stage'
    gi=np.empty((N,15),np.int32);gd=np.empty((N,15),np.float32)
    gi[:256],gd[:256]=pilot_i,pilot_d
    gi[256:],gd[256:]=mathcore.nearest(x[256:],x,ids[256:],ids)
    global_witness=mathcore.check_search(x,x,ids,ids,gi,gd)
    li=np.empty_like(gi);ld=np.empty_like(gd);local_witness=[]
    for label in range(16):
        rows=np.flatnonzero(owner==label)
        a,b=mathcore.nearest(x[rows],x[rows],ids[rows],ids[rows])
        local_witness.append(mathcore.check_search(x[rows],x[rows],ids[rows],ids[rows],a,b,witnesses=2))
        li[rows],ld[rows]=rows[a],b
    np.savez_compressed(out/'graphs.npz',global_indices=gi,global_distances=gd,
                        local_indices=li,local_distances=ld)
    cross=(owner[gi]!=owner[:,None]).mean(1)
    immutable(out/'graphs.json',dict(status='complete',registration=bind(REG),dataset=ds,
        preparation=bind(out/'prepare.json'),graphs=bind(out/'graphs.npz'),global_witness=global_witness,
        local_witness=local_witness,global_graph_cross_leaf_fraction=float(cross.mean()),
        cross_leaf_quantiles=np.quantile(cross,[0,.1,.5,.9,.99,1]).tolist(),
        target_scope='Global graph uses all65536 support rows; local graphs use each frozen leaf. Target/radius and negative-population changes are part of this decomposition, not isolated model capacity.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    s.close()

if __name__=='__main__':graphs(sys.argv[1])
