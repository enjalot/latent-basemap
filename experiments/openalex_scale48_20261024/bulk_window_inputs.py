"""Bind whole-tile routing to the actual current support hierarchy and anchors."""
from .common import *
from . import support_reference_transfer as matched
from .public_source import Source
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
from experiments.openalex_windows_20261024.scale_atlas import vote_owner
import numpy as np

CASES=[(2,1000000),(4,1000000),(2,4000000),(4,4000000)]
BASELINE='querymultistart_ff4_s2'


def case(support,count):
    support,count=int(support),int(count);assert (support,count) in CASES
    p=matched.paths(support,count);name=p['cold'];key=f'support{support}m-ref{count//1000000}m'
    folder=ROOT/'reports/bulk-window-routing'/key
    return dict(support=support,count=count,key=key,name=name,role=p['role'],panel=p['panel'],
        fit=ROOT/'fits'/name/'fit.json',placement=ROOT/'placements'/name/BASELINE/'dev_queries.00000000-4096.json',
        anchors=(PRIOR/'anchors-2m' if support==2 else ROOT/'anchors-4m')/'openalex-denseon/dev_queries.json',
        registration=ROOT/'registrations/bulk-window-routing'/(key+'.json'),folder=folder,
        routes=folder/'routes.json',scores=folder/'scores.json',diagnostics=folder/'diagnostics.json',gate=folder/'gate.json',
        global_score=ROOT/'scores'/name/BASELINE/p['panel']/'summary.json',
        tile_score=ROOT/'tile-scores'/name/BASELINE/p['panel']/'summary.json')


def array(binding):
    assert bind(binding['path'])==binding
    return np.load(binding['path'],mmap_mode='r')


def context(support,count):
    c=case(support,count);fit=read(c['fit']);assert fit['status']=='complete'
    assert fit['reference_count']==fit['fitted_rows']==c['count'] and fit['dimension']==2
    assert fit['reference_role']==c['role'] and fit['panel']==c['panel']
    assert not fit['query_interactions'] and not fit['all_evaluated_queries_fitted']
    assert bind(fit['partition']['path'])==fit['partition'];p=read(fit['partition']['path'])
    assert p['source_support_rows']==c['support']*1000000 and p['reference_count']==c['count']
    assert p['query_offset']==c['count'] and p['realized_leaves']==512
    for key in ['original_teacher','original_partition']:assert bind(p[key]['path'])==p[key]
    teacher=read(p['original_teacher']['path']);training=read(p['original_partition']['path'])
    assert teacher['training_rows']==training['training_rows']==c['support']*1000000
    assert teacher['partition']==p['original_partition'] and p['geometry']==training['geometry']
    assert p['lower']==training['lower'] and p['upper']==training['upper']
    assert 'metis512' in p['original_partition']['path']
    a=read(c['anchors']);assert a['status']=='complete' and a['role']=='dev_queries' and a['rows']==4096
    assert a['source_anchor_training_rows']==c['support']*1000000
    assert a['training_gather']==training['training_source_graph']['gather_receipt']
    assert bind(a['training_gather']['path'])==a['training_gather']
    anchors=array(a['neighbors']);assert anchors.shape==(4096,15)
    assert ((anchors>=0)&(anchors<c['support']*1000000)).all()
    training_owner=array(training['owner']);owner=array(p['owner']);ids=array(p['ids'])
    n=c['count'];assert owner.shape==ids.shape==(n+4096,)
    assert len(np.unique(ids))==len(ids)
    source=Source('openalex-denseon')
    try:
        refs=source.arrays(c['role']);queries=source.arrays('dev_queries')
        np.testing.assert_array_equal(ids[:n],refs[1][:n]);np.testing.assert_array_equal(ids[n:],queries[1])
        np.testing.assert_array_equal(array(a['stable_ids_prefix_of'])[:4096],queries[1])
        source_roles={role:dict(rows=bind(v[2]),ids=bind(v[3])) for role,v in [(c['role'],refs),('dev_queries',queries)]}
    finally:source.close()
    anchor_owners=np.asarray(training_owner[anchors],np.int32)
    np.testing.assert_array_equal(vote_owner(anchor_owners),owner[n:])
    placement=read(c['placement']);assert placement['status']=='complete' and placement['fit']==bind(c['fit'])
    assert placement['method']==BASELINE and placement['bitwise_independent_requests']
    assert not placement['query_interactions'] and placement['reference_coordinates_unchanged']
    q=array(placement['coordinates']);r=array(fit['coordinates'])
    assert q.shape==(4096,2) and r.shape==(n,2) and np.isfinite(q).all() and np.isfinite(r).all()
    geo=Rectangles(p)
    np.testing.assert_array_equal(geo.route(q)[0][:,1],owner[n:])
    np.testing.assert_array_equal(geo.route(r)[0][:,1],owner[:n])
    populations=np.bincount(owner[:n],minlength=512);assert len(populations)==512 and populations.min()>128
    lower=array(p['lower']);upper=array(p['upper'])
    bindings=dict(parent_fit=bind(c['fit']),placement=bind(c['placement']),reference_coordinates=fit['coordinates'],
        query_coordinates=placement['coordinates'],reference_partition=fit['partition'],
        training_teacher=p['original_teacher'],training_partition=p['original_partition'],
        training_owner=training['owner'],training_gather=a['training_gather'],
        anchor_receipt=bind(c['anchors']),anchors=a['neighbors'],anchor_query_ids=a['stable_ids_prefix_of'],
        owner=p['owner'],ids=p['ids'],lower=p['lower'],upper=p['upper'],source_roles=source_roles)
    return dict(case=c,fit=fit,partition=p,training=training,queries=q,references=r,ids=ids,owner=owner,
        anchor_owners=anchor_owners,populations=populations,lower=lower,upper=upper,bindings=bindings)
