"""Bounded source-neighborhood inputs for a Fineweb matched-K scale audit."""
from .common import *
from .public_source import Source
from .region_purity_source import setup, blocks
from .region_purity_core import squared_distances,roundoff_bound
from .neighborhood_overlap_core import KS,STATISTICS,membership
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from experiments.benchmark_20261019.truth import array_sha256
import numpy as np
import sys
import time

REG=ROOT/'registrations/fineweb-neighborhood-overlap-v1.json'
BASE=ROOT/'data/neighborhood-overlap/jina-fineweb-en/ref_heldout'
OUT=BASE/'complete.json'


def register():
    catalog=ROOT/'registrations/benchmark-density-catalog-v1.json'
    conditions=[r for r in read(catalog)['conditions'] if r['dataset']=='jina-fineweb-en']
    assert len(conditions)==9
    assert {(r['method'],r['training_rows']) for r in conditions}=={
        (m,n) for m in ['N2','U2-d','U2-n60'] for n in [524288,2000000,4000000]}
    selector=ROOT/'data/region-purity/jina-fineweb-en/ref_heldout/complete.json'; selected=read(selector)
    qualification=ROOT/'reports/neighborhood-overlap-core-qualification-v1.json'; q=read(qualification)
    assert q['status']=='passed' and q['core']==bind(Path(__file__).with_name('neighborhood_overlap_core.py'))
    keys={(r['method'],r['training_rows']):r['key'] for r in conditions};pairs=[]
    for method in ['N2','U2-d','U2-n60']:
        for a,b in [(524288,2000000),(2000000,4000000)]:
            pairs.append(dict(control=keys[method,a],candidate=keys[method,b],axis='training_size'))
    for n in [524288,2000000,4000000]:
        for method in ['U2-d','U2-n60']:
            pairs.append(dict(control=keys['N2',n],candidate=keys[method,n],axis='method'))
    deps=[Path(__file__).with_name(name) for name in ['neighborhood_overlap_core.py','region_purity_core.py',
        'region_purity_source.py','public_source.py','global_structure_core.py']]
    immutable(REG,dict(status='registered',dataset='jina-fineweb-en',conditions=conditions,paired_comparisons=pairs,
        catalog=bind(catalog),qualification=bind(qualification),source_producer=bind(Path(__file__)),
        dependencies=[bind(p) for p in deps],query_selection=bind(selector),query_positions=selected['query_positions'],
        query_count=128,reference_role='ref_heldout',reference_count=1000000,ks=list(KS),statistics=list(STATISTICS),
        metadata=bind(ROOT/'registrations/public-dev-metadata-v1.json'),max_saved_source_candidates=8000000,
        source_metric='FP32 row normalization, then explicit FP64 component squared Euclidean distances from region_purity_core. This shares the region-purity source geometry and is distinct from canonical FP32 cosine truth.',
        source_algorithm='First find provisional maximum-K cutoffs with FP64 norm/dot distances. A second full pass includes every row within cutoff plus twice the conservative error bound, recomputes all candidate distances from components and retains all exact maximum-K cutoff ties. Three complete-reference component witnesses verify the full selected sets. A candidate-count cap fails explicitly; it never truncates ties or drops queries.',
        map_metric='Canonical ordered FP64 component squared Euclidean distances, full fixed heldout-1M reference universe. Conservative tree candidate balls and three full-reference cutoff/score witnesses per map.',
        definition='For each K, sum source and map fractional membership products over common reference IDs and divide by K. This is expected overlap under independent uniform source/map cutoff tie draws. Source and map neighborhoods both have mass K. Also report (recovery-K/N)/(1-K/N), using N references because queries are disjoint, and the source tie ceiling sum(source membership squared)/K.',
        interpretation='Matched-K neighborhood preservation bridges source-top15 recovery and global ordering. B2000 in the main benchmark still means recovery of source top15 within 2000 candidates; it is not this matched-K measure. Source ties can lower the attainable raw score; a fully collapsed source or map yields chance-adjusted zero. No full co-ranking matrix, trustworthiness or continuity statistic is claimed.',
        scope='Post-outcome diagnostic motivated by Fineweb local losses versus broad-ordering gains. Freeze all nine canonical method/scale conditions, including pending 4M fits, and twelve paired contrasts. Reuse the 128 queries fixed before this diagnostic. No fitting, selection gate or protected outcomes.',
        uncertainty='Pointwise 2000-draw paired public identity-family bootstrap on the fixed 128-query sample. Conditional on source population and maps; excludes optimizer, sample-selection and post-outcome diagnostic-choice uncertainty.',
        literature=dict(title='Quality assessment of dimensionality reduction: Rank-based criteria',authors='Lee and Verleysen',year=2009,
            url='https://perso.uclouvain.be/michel.verleysen/papers/neurocomputing09jl.pdf',doi='https://doi.org/10.1016/j.neucom.2008.12.017',
            adaptation='Matched-size neighborhood-overlap diagnostic motivated by co-ranking blocks; independent query/reference roles and explicit fractional tie expectations differ from the within-population strict-rank formulation.'),
        protected_roles_opened=False,registered_utc=now()))
    jid='fineweb-neighborhood-overlap-source-v1'
    job(jid,[PYTHON,'-m',MODULE+'.neighborhood_overlap_source','run'],gpu=True,seconds=600,threads=4,memory=8,disk=.2,
        outputs=[OUT],dependencies=[REG,qualification,selector],priority=68)
    validate(read(ROOT/'specs'/(jid+'.job.json')),read(ROOT/'campaign.json'))
    print('Registered Fineweb matched-K diagnostic: nine conditions and twelve contrasts')


def run():
    start=time.monotonic();r=read(REG);assert r['source_producer']==bind(Path(__file__)) and not OUT.exists()
    for b in [r['qualification'],r['metadata'],r['query_selection'],r['query_positions'],*r['dependencies']]:assert bind(b['path'])==b
    torch=setup();source=Source(r['dataset']);qrows=np.load(r['query_positions']['path'])
    assert qrows.shape==(128,) and len(np.unique(qrows))==128
    full_qids=source.arrays('dev_queries')[1]
    qids=np.asarray(full_qids[qrows]);rids=source.arrays(r['reference_role'])[1]
    assert len(rids)==r['reference_count'] and not np.intersect1d(qids,rids).size
    inherited=read(r['query_selection']['path'])
    assert array_sha256(qids)==inherited['query_ids_sha256']
    assert array_sha256(np.sort(rids))==inherited['reference_ids_set_sha256'][str(len(rids))]
    query=source.vectors('dev_queries',qrows,normalize=True).astype(np.float64)
    qt=torch.as_tensor(query,device='cuda');qnorm=(qt*qt).sum(1)
    assert bool(((qnorm>.999)&(qnorm<1.001)).all())
    maximum=max(r['ks']);best=torch.full((len(qrows),maximum),float('inf'),dtype=torch.float64,device='cuda')
    BASE.mkdir(parents=True,exist_ok=True)
    def distances(x):
        xt=torch.as_tensor(x,device='cuda');norm=(xt*xt).sum(1)
        assert bool(((norm>.999)&(norm<1.001)).all())
        return (qnorm[:,None]+norm[None,:]-2*(qt@xt.T)).clamp_min(0)
    for begin,end in blocks([len(rids)]):
        x=source.vectors(r['reference_role'],slice(begin,end),normalize=True).astype(np.float64)
        d=distances(x);best=torch.topk(torch.cat((best,d),dim=1),maximum,dim=1,largest=False,sorted=False).values
        write(BASE/'progress.json',dict(phase='provisional_cutoffs',rows=end,total=len(rids),updated_utc=now()))
    provisional=best.max(1).values.cpu().numpy();del best,d
    tolerance=roundoff_bound(query.shape[1],2.)
    positions=[[] for _ in qrows];exact=[[] for _ in qrows];witness_rows=[0,64,127]
    full=np.empty((3,len(rids)),np.float64);total=0;max_error=0.
    for begin,end in blocks([len(rids)]):
        x=source.vectors(r['reference_role'],slice(begin,end),normalize=True).astype(np.float64)
        approximate=distances(x).cpu().numpy()
        for i in range(len(qrows)):
            selected=np.flatnonzero(approximate[i]<=provisional[i]+2*tolerance)
            if len(selected):
                value=squared_distances(query[i],x[selected]);error=float(np.max(abs(value-approximate[i,selected])))
                assert error<=tolerance;max_error=max(max_error,error)
                positions[i].append(selected+begin);exact[i].append(value);total+=len(selected)
                assert total<=r['max_saved_source_candidates'],'Source candidate cap exceeded; ties are not truncated'
        for j,i in enumerate(witness_rows):full[j,begin:end]=squared_distances(query[i],x)
        write(BASE/'progress.json',dict(phase='exact_candidate_distances',rows=end,total=len(rids),candidates=total,updated_utc=now()))
    kept_positions=[];kept_distances=[];lengths=[];details=[]
    for i in range(len(qrows)):
        p=np.concatenate(positions[i]);d=np.concatenate(exact[i]);assert len(d)>=maximum
        cutoff=np.partition(d,maximum-1)[maximum-1];mask=d<=cutoff;p=p[mask];d=d[mask]
        assert np.all(np.diff(p)>0)
        if i in witness_rows:
            oracle=full[witness_rows.index(i)];oracle_cut=np.partition(oracle,maximum-1)[maximum-1]
            np.testing.assert_array_equal(p,np.flatnonzero(oracle<=oracle_cut));np.testing.assert_array_equal(d,oracle[p])
        kept_positions.append(p);kept_distances.append(d);lengths.append(len(p))
        details.append(dict(query_position=int(qrows[i]),candidate_count=len(p),budgets=[dict(k=k,**membership(d,k)[1]) for k in r['ks']]))
    arrays={}
    for key,value in dict(offsets=np.r_[0,np.cumsum(lengths)].astype(np.int64),positions=np.concatenate(kept_positions),
        squared_distances=np.concatenate(kept_distances),query_positions=qrows,query_ids=qids).items():
        path=BASE/(key+'.npy');assert not path.exists();np.save(path,value);arrays[key]=bind(path)
    source.close()
    immutable(OUT,dict(status='complete',registration=bind(REG),source=bind(Path(__file__)),dataset=r['dataset'],
        reference_role=r['reference_role'],reference_count=len(rids),query_count=len(qrows),arrays=arrays,
        selected_query_ids_sha256=array_sha256(qids),ordered_reference_ids_sha256=array_sha256(rids),
        full_query_ids_sha256=array_sha256(full_qids),
        ordered_reference_ids_content_sha256=hashlib.sha256(np.ascontiguousarray(rids).view(np.uint8)).hexdigest(),
        full_query_ids_content_sha256=hashlib.sha256(np.ascontiguousarray(full_qids).view(np.uint8)).hexdigest(),
        reference_ids_set_sha256=array_sha256(np.sort(rids)),details=details,component_error_bound=tolerance,
        largest_observed_candidate_distance_error=max_error,source_component_witness_rows=witness_rows,
        all_witness_candidates_and_distances_exact=True,source_role_manifest=source.record['role_manifest'],
        self_matches_absent=True,source_metric=r['source_metric'],protected_roles_opened=False,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Matched-K source neighborhoods complete',sum(lengths),round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':{'register':register,'run':run}[sys.argv[1]]()
