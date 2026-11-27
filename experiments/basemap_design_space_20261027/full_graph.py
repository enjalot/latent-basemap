"""Preserve neighborhood support while excluding internal-validation families."""
from .common import *
from .jobs import enqueue,spec
import numpy as np
import sys
import time

REG=ROOT/'registrations/allowed-training-graph-v1.json'
OUT=ROOT/'reports/allowed-training-graph-v1.json'


def register():
    pilot=ROOT/'reports/pilot-substrate-v1.json';p=read(pilot)
    source_reg=read(checked(p['registration']))
    immutable(REG,dict(status='registered',experiment_id='BDS-DATA-01-full-graph-v1',created_utc=now(),
        source=bind(__file__),pilot=bind(pilot),roles=source_reg['roles'],
        base=source_reg['base'],fuzzy=source_reg['fuzzy'],
        reason='Pilot induction retained only839518/48832140 edges and left16269/262151 rows isolated. Before any student outcome, retain all original2M training rows except whole internal-validation families. This changes the initial fitting population explicitly; actual rows/work are reported.',
        scope='Initial mechanisms within unchanged per-card screen caps, not an additional large followup allocation. P1 admission still requires measured qualification/forecast. No student can use internal validation or external roles.',
        intervention='Filter symmetric weighted source graph to permitted rows and relabel indices; keep source weights. No source relationships or embeddings added.',
        serving='Original embedding only. Existing gathered source is read lazily, not duplicated.',
        outputs=[str(OUT)]))
    enqueue(spec('allowed-training-graph-v1',MODULE+'.full_graph',['run'],threads=2,memory=10,
        seconds=600,disk=.8,outputs=[OUT],card='shared',experiment='BDS-DATA-01-full-graph-v1',
        registration=REG,sources=[__file__,Path(__file__).with_name('common.py')]))


def run():
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    start=time.monotonic();r=read(REG);checked(r['source'])
    roles=read(checked(r['roles']));b=read(checked(r['base']))
    val=np.load(checked(roles['arrays']['validation.parent_positions']))
    mask=np.ones(roles['parent_train_rows'],bool);mask[val]=False
    allowed=np.flatnonzero(mask);mapping=np.full(len(mask),-1,np.int32)
    mapping[allowed]=np.arange(len(allowed),dtype=np.int32)
    with np.load(checked(r['fuzzy'])) as e:
        source=e['sources'];target=e['targets'];weight=e['weights']
        keep=mask[source]&mask[target]
        si=mapping[source[keep]];ti=mapping[target[keep]];w=weight[keep]
    out=ROOT/'data/allowed-training-v1';out.mkdir(exist_ok=False)
    pos=out/'parent_positions.npy';np.save(pos,allowed)
    edges=out/'fuzzy_edges.npz';np.savez(edges,sources=si,targets=ti,weights=w,n_nodes=np.asarray(len(allowed)))
    graph=csr_matrix((w,(si,ti)),shape=(len(allowed),len(allowed)))
    ncomp,labels=connected_components(graph,directed=False)
    cp=out/'components.npy';np.save(cp,labels)
    degree=np.diff(graph.indptr)
    immutable(OUT,dict(status='complete',experiment_id='BDS-DATA-01-full-graph-v1',registration=bind(REG),
        parent_positions=bind(pos),edges=bind(edges),components=bind(cp),
        training_rows=len(allowed),excluded_validation_rows=len(val),edge_count=len(si),
        isolated_rows=int((degree==0).sum()),component_count=int(ncomp),
        degree_quantiles=np.quantile(degree,[0,.1,.5,.9,1]).tolist(),
        graph_role='Existing training2M minus entire internal validation families',
        family_validation_excluded=True,external_roles_opened=False,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print(json.dumps(dict(status='complete',rows=len(allowed),edges=len(si),isolated=int((degree==0).sum()))),flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
