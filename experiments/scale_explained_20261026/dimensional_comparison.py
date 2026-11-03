"""A bounded 2D/3D pipeline comparison after the 2D composition checks."""
from .common import *
from .jobs import enqueue,spec
from . import halving_nd as core,map_score,replication_queries
from experiments.openalex_scale48_20261024 import query_voxel_search as old
from experiments.openalex_scale48_20261024 import reference_voxel_evaluation as old_eval
from experiments.openalex_scale48_20261024 import global_structure_core as uncertainty
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
import multiprocessing as mp
import numpy as np
import sys
import time

REG=ROOT/'registrations/dimensional-halving-comparison-v1.json'
QUAL=ROOT/'reports/dimensional-halving-qualification-v1.json'
BASE=ROOT/'dimensional/halving-v1'
REPORT=ROOT/'reports/dimensional-halving-comparison-v1.json'
ARMS=['baseline','voxel3d','pca2d']


def load(b):return np.load(checked(b),mmap_mode='r')


def sources():
    return [bind(__file__),*[bind(v.__file__) for v in [core,core.old,core.nd,core.nd.lines,
        map_score,map_score.ranker,map_score.restricted,uncertainty]]]


def register():
    # The primary2D composition evidence is complete before this stage starts.
    recall=ROOT/'reports/density-halving-retrieval-v1.json'
    regions=ROOT/'reports/composition-density-regions-v1.json'
    assert read(recall)['status']=='complete' and read(regions)['status']=='complete'
    cases=[]
    for arm in ARMS:
        c=old.case(2,1000000,arm);fit=read(c['fit']);assert fit['status']=='complete'
        cases.append(dict(arm=arm,fit=bind(c['fit']),
            preparation=bind(PRIOR/'data/reference-only-queries'/c['name']/'complete.json'),
            baseline=bind(old.placement(c,old.LINES[1])),four_start=bind(old.placement(c,old.PRIMARY)),
            four_start_global=bind(old_eval.score_path(c,old.PRIMARY)),
            four_start_tile=bind(old_eval.tile_path(c,old.PRIMARY)),density=bind(old_eval.density_path(c)),
            inherited_gate=bind(c['gate'])))
    c=next(x for x in read(ROOT/'registrations/density-halving-composition-v1.json')['cases'] if x['key']=='support2m-ref1m')
    immutable(REG,dict(status='registered',source=bind(__file__),sources=sources(),adapter=core.ADAPTATION,
        two_dimensional_admission=dict(composition_recall=bind(recall),density_region_sensitivity=bind(regions),
            interpretation='The completed2D compositions have interpretable recall/density tradeoffs. This admits an insertion-only dimensional comparison, not a new4M3D fit.'),
        cases=cases,density_2d_case=c,density_2d_score=bind(ROOT/'scores/composition/support2m-ref1m/summary.json'),
        native_halving_control=c['controls']['native_halving'],
        groups=read(PRIOR/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'],
        old_3d_qualification=bind(old.core_qualification.QUAL),
        known_prior='On these same public queries,3Dfour-start improved B15 but failed the broader-budget noninferiority gate; PCA2D also failed. Their outcomes are known. This is a registered new-method development comparison, not independent confirmation.',
        hypothesis='Compare the newer halving8to4 insertion on frozen native2D, voxel3D and PCA2D maps; determine whether the previously observed local-recovery/broad-budget tradeoff remains.',
        design='Actual2M source support, same1M heldout references,4096 identical development queries, matched original owner membership and source15 neighbor IDs. All three maps reuse their qualified geometry/line baseline.2D calls the exact original race.3D uses the original golden-angle bidirectional directions and unchanged8to4 race. No reference coordinates are fitted or altered.',
        primary='Voxel3D halving minus native2D halving; also compare against the completed density2D halving composition. Keep all six global budgets and owner-only recall, source excess, inverse budgets, density and incremental search cost.',
        gate='For both2Dcomparators: B15 mean>=.001 and Bonferroni97.5% paired-family lower>0; all other global-budget95% lower>=-.002. Additionally3D owner-only B15 lower>=-.002 versus native2D. A failed gate is retained; no larger3D fit is automatically admitted. Density/visualization tradeoffs remain explicit even if the recall screen passes.',
        uncertainty='10000 paired identity-family draws, seed20261026. Two B15 contrasts have97.5% intervals. Public development, one set of coarse initializers and frozen reference fits; no independent whole-pipeline seed or unseen3D-query claim.',
        cost='All maps recompute the same new race and record individual CPU/wall/proposal/sweep work. This is incremental search cost; previous source lookup, initializers, Fermi and line stages remain inherited prerequisites.3D and PCA share one reference fit; never count it twice.',
        limitations='DifferentN2/N3coarse initializers and dimension-dependent geometric directions make this a complete-pipeline comparison, not an isolated dimension intervention. No new3Drouter or browser-rendering benchmark is inferred.',registered_utc=now()))
    enqueue(spec('dimensional-halving-qualification-v1',MODULE+'.dimensional_comparison',['qualify'],
        threads=2,memory=4,seconds=900,disk=.01,outputs=[QUAL]),dependencies=[{**bind(REG),'status':'registered'}])
    placements=[]
    for arm in ARMS:
        output=BASE/arm/'placement.json';placements.append(dict(path=str(output),status='complete'))
        enqueue(spec('dimensional-halving-place-'+arm+'-v1',MODULE+'.dimensional_comparison',['place',arm],
            threads=4,memory=8,seconds=1800,disk=.03,outputs=[output]),dependencies=[dict(path=str(QUAL),status='passed')])
    for arm in ARMS:
        for method in ['four_start','halving']:
            enqueue(spec('dimensional-halving-score-'+arm+'-'+method+'-v1',MODULE+'.dimensional_comparison',['score',arm,method],
                threads=2,memory=8,seconds=1200,disk=.08,outputs=[BASE/arm/method/'summary.json']),dependencies=placements)
    enqueue(spec('dimensional-halving-report-v1',MODULE+'.dimensional_comparison',['report'],
        threads=2,memory=4,seconds=600,disk=.02,outputs=[REPORT]),dependencies=[
            dict(path=str(BASE/a/m/'summary.json'),status='complete') for a in ARMS for m in ['four_start','halving']])


def validate():
    reg=read(REG);assert reg['source']==bind(__file__) and reg['sources']==sources() and reg['adapter']==core.ADAPTATION
    q=read(checked(reg['old_3d_qualification']));assert q['status']=='passed' and q['core']==bind(core.nd.__file__)
    return reg


def context(arm):
    reg=validate();c=next(v for v in reg['cases'] if v['arm']==arm);fit=read(checked(c['fit']))
    p=read(checked(fit['partition']));world=load(fit['coordinates']);n=fit['reference_count']
    assert n==1000000 and fit['source_support_rows']==2000000
    base=read(checked(c['baseline']));prep=read(checked(c['preparation']))
    assert base['fit']==prep['fit']==c['fit'] and base['bitwise_independent_requests']
    return reg,c,fit,p,world,n,load(fit['query_source15']),load(base['coordinates']),{k:load(v) for k,v in prep['arrays'].items()}


def qualify():
    from threadpoolctl import threadpool_limits
    from experiments.benchmark_20261019 import metrics
    from experiments.benchmark_20261019.truth import array_sha256
    from scipy.spatial import cKDTree
    threadpool_limits(1);reg=validate();rng=np.random.default_rng(20261026);records=[]
    for dim in [2,3]:
        for kind in ['normal','duplicates','collapsed','zero_radius']:
            points=rng.uniform(.05,.95,(96,dim))
            if kind=='duplicates':points[:35]=points[0]
            if kind=='collapsed':points[:]=.5
            positive=points[rng.choice(len(points),15,replace=False)]
            baseline=points[0];radius=0. if kind=='zero_radius' else .2
            lo=np.zeros(dim);hi=np.ones(dim)
            a=core.optimize(points,positive,baseline,radius,lo,hi)
            b=core.optimize(points,positive,baseline,radius,lo,hi)
            for k in a:np.testing.assert_array_equal(a[k],b[k])
            if dim==2:
                native=core.old.optimize(points,positive,baseline,radius,lo,hi,'halving8to4')
                for k in a:np.testing.assert_array_equal(a[k],native[k])
            full=core.nd.full_scores(points,np.vstack([baseline,a['coordinates']]),positive)
            assert full[1]==a['proxy'] and full[1]>=full[0]
            np.testing.assert_array_equal(core.nd.scores(cKDTree(points),points,a['first_coordinates'],positive),a['first_scores'])
            assert a['sweeps']==len(a['seed_indices'])+min(4,len(a['seed_indices']))
            assert ((a['coordinates']>=lo)&(a['coordinates']<=hi)).all()
            # Qualify the restricted-view scorer in both dimensions against
            # the canonical exhaustive metric, including fractional truth.
            ri=np.arange(96,dtype=np.int64)+100;qi=np.array([99999],np.int64)
            ids=ri[np.r_[np.arange(12),np.arange(80,84)]];weights=np.r_[np.ones(14),.5,.5]
            truth=dict(offsets=np.array([0,16],np.int64),ids=ids,weights=weights,
                query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(ri))
            group=np.r_[np.zeros(64,np.int64),np.ones(32,np.int64)]
            actual=map_score.view_score(baseline[None],points,qi,ri,truth,group,[np.array([0])])
            expected=metrics.score_exact(baseline[None],points,qi,ri,truth,eligible_offsets=np.array([0,64]),eligible_ids=ri[:64],
                budgets=metrics.PRIMARY_BUDGETS,scaled_fractions=metrics.SCALED_FRACTIONS)
            for k in ['recall','rank_strictly_closer','rank_tie_count','map_top15_reference_ids','eligible_reference_count']:
                np.testing.assert_array_equal(actual[k],expected[k])
            records.append(dict(dimension=dim,fixture=kind,exact_proxy=True,restricted_metric_replay=True,bitwise_repeated_request=True))
    reg,c,fit,p,world,n,anchors,initial,a=context('baseline')
    oldmap=load(read(checked(reg['native_halving_control']))['coordinates']);owner=load(p['owner'])
    for row in [0,2048,4095]:
        points=np.asarray(world[np.flatnonzero(owner[:n]==owner[n+row])])
        v=core.optimize(points,np.asarray(world[anchors[row]]),initial[row],a['scale'][row],a['lower'][row],a['upper'][row])
        np.testing.assert_array_equal(v['coordinates'],oldmap[row])
    immutable(QUAL,dict(status='passed',registration=bind(REG),fixtures=records,
        native2d_saved_replay_rows=[0,2048,4095],all_research_map_predictions_pending=True,completed_utc=now()))


def single_thread():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def task(args):
    rows,points,positive,initial,scale,lo,hi=args;result=[]
    for i,row in enumerate(rows):
        wall=time.perf_counter();cpu=time.process_time()
        v=core.optimize(points,positive[i],initial[i],scale[i],lo[i],hi[i])
        result.append((int(row),v,time.perf_counter()-wall,time.process_time()-cpu))
    return result


def place(arm):
    reg,c,fit,p,world,n,anchors,initial,a=context(arm);assert read(QUAL)['status']=='passed'
    start=time.perf_counter();owner=load(p['owner']);ids=load(p['ids']);reference_owner=owner[:n];qo=owner[n:]
    assert (reference_owner[anchors]==qo[:,None]).all()
    native=context('baseline');np.testing.assert_array_equal(owner,load(native[3]['owner']));np.testing.assert_array_equal(ids,load(native[3]['ids']))
    np.testing.assert_array_equal(anchors,native[6])
    order=np.argsort(reference_owner,kind='stable');counts=np.bincount(reference_owner);starts=np.r_[0,np.cumsum(counts)]
    tasks=[]
    for cell in np.unique(qo):
        rows=np.flatnonzero(qo==cell);points=np.asarray(world[order[starts[cell]:starts[cell+1]]])
        tasks.append((rows,points,np.asarray(world[anchors[rows]]),initial[rows],a['scale'][rows],a['lower'][rows],a['upper'][rows]))
    result=np.empty_like(initial);wall=np.empty(len(initial));cpu=np.empty(len(initial));sweeps=np.empty(len(initial),np.int32)
    proposals=np.empty(len(initial),np.int64);before=np.empty(len(initial));after=np.empty(len(initial));seen=np.zeros(len(initial),bool)
    with mp.get_context('spawn').Pool(4,initializer=single_thread) as pool:
        for output in pool.imap_unordered(task,tasks,chunksize=1):
            for row,v,w,t in output:
                assert not seen[row];seen[row]=True;result[row]=v['coordinates'];wall[row]=w;cpu[row]=t
                sweeps[row]=v['sweeps'];proposals[row]=v['proposals'].sum();after[row]=v['proxy']
    assert seen.all()
    for args in tasks:
        for i,row in enumerate(args[0]):
            check=core.nd.full_scores(args[1],np.vstack([initial[row],result[row]]),args[2][i])
            before[row]=check[0];assert check[1]==after[row] and check[1]>=check[0]
    for row in [4095,2048,0]:
        cell=qo[row];points=np.asarray(world[order[starts[cell]:starts[cell+1]]])
        repeat=core.optimize(points,np.asarray(world[anchors[row]]),initial[row],a['scale'][row],a['lower'][row],a['upper'][row])
        np.testing.assert_array_equal(repeat['coordinates'],result[row]);assert repeat['proxy']==after[row]
    replay=None
    if arm=='baseline':
        oldmap=load(read(checked(reg['native_halving_control']))['coordinates'])
        np.testing.assert_array_equal(result,oldmap);replay=reg['native_halving_control']
    audit=Rectangles(p).audit(initial,result)
    assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
    saved=replication_queries.save(BASE/arm/'arrays',dict(coordinates=result,wall_seconds=wall,cpu_seconds=cpu,
        sweeps=sweeps,proposals=proposals,proxy_before=before,proxy_after=after))
    immutable(BASE/arm/'placement.json',dict(status='complete',registration=bind(REG),qualification=bind(QUAL),
        arm=arm,fit=c['fit'],arrays=saved,coordinates=saved['coordinates'],containment=audit,
        source_neighbors_owners_and_ids_identical_to_native=True,native_all4096_exact_replay=replay,
        full_owner_proxy_monotonicity_all4096=True,independent_reversed_request_rows=[4095,2048,0],
        method_worker_wall_seconds=float(wall.sum()),method_CPU_seconds=float(cpu.sum()),
        mean_sweeps=float(sweeps.mean()),mean_proposals=float(proposals.mean()),
        evaluation_truth_opened=False,elapsed_seconds=time.perf_counter()-start,completed_utc=now()))


def score(arm,method):
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.benchmark_20261019 import metrics
    from experiments.openalex_scale48_20261024.public_source import Source
    reg,c,fit,p,world,n,anchors,initial,a=context(arm);assert method in ['halving','four_start'];start=time.perf_counter()
    frozen=[bind(BASE/aa/'placement.json') for aa in ARMS]
    pp=checked(c['four_start']) if method=='four_start' else BASE/arm/'placement.json'
    placement=read(pp);q=load(placement['coordinates']);ids=load(p['ids']);qi=ids[n:];ri=ids[:n];owner=load(p['owner'])
    before=read(checked(c['four_start_global']));tp=before['identity']['truth'];checked(tp)
    meta,arrays=_load_truth_panel(Path(tp['path']).parent);truth={**meta,**arrays}
    global_value,proof=map_score.global_score(q,world[:n],qi,ri,truth,dict(fit=c['fit'],truth=tp,dimension=fit['dimension']))
    tile=map_score.view_score(q,world[:n],qi,ri,truth,owner[:n],(np.array([x]) for x in owner[n:]))
    replay=[]
    if method=='four_start':
        for view,actual,old_path in [('global',global_value,c['four_start_global']),('tile',tile,c['four_start_tile'])]:
            expected=read(checked(old_path))
            for k in ['recall','rank_strictly_closer','rank_tie_count']:
                np.testing.assert_array_equal(actual[k],load(expected['arrays'][k]))
            replay.append(old_path)
    source=Source('openalex-denseon');np.testing.assert_array_equal(source.arrays('ref_heldout')[1],ri)
    raw=source.vectors('dev_queries')
    output={}
    for view,value in [('global',global_value),('tile',tile)]:
        excess,receipt=metrics._top15_source_excess(source.store,source.arrays('ref_heldout')[0],raw,value,arrays['cutoff'],meta['metric'])
        value['top15_source_distance_excess']=excess
        output[view]=dict(**map_score.save(BASE/arm/method/view,value),
            source_distance_excess=metrics._distance_excess_summary(excess),source_read_receipt=receipt)
    source.close()
    immutable(BASE/arm/method/'summary.json',dict(status='complete',registration=bind(REG),arm=arm,method=method,
        fit=c['fit'],placement=bind(pp),all_predictions_frozen=frozen,truth=tp,query_ids=p['ids'],
        dimension=fit['dimension'],reference_count=n,views=output,qualification=proof,
        historical_all4096_metric_replays=replay,elapsed_seconds=time.perf_counter()-start,completed_utc=now()))


def report():
    reg=validate();groups=load(reg['groups']);scores={};records=[];contrasts={}
    for arm in ARMS:
        for method in ['four_start','halving']:
            path=BASE/arm/method/'summary.json';d=read(path);assert d['status']=='complete' and d['registration']==bind(REG)
            scores[(arm,method)]=d
            records.append(dict(arm=arm,method=method,score=bind(path),
                views={v:{k:dd[k] for k in ['means','inverse_summary','source_distance_excess','coverage_mean']} for v,dd in d['views'].items()}))
    def recall(arm,method,view='global'):return load(scores[(arm,method)]['views'][view]['arrays']['recall'])
    density_path=checked(reg['density_2d_score']);density=read(density_path)
    assert density['status']=='complete' and density['case']['fit']==reg['density_2d_case']['fit']
    assert density['identity']['truth']==scores[('baseline','halving')]['truth']
    density_recall=load(density['global_score']['arrays']['recall'])
    matrices=dict(voxel_minus_native=recall('voxel3d','halving')-recall('baseline','halving'),
        voxel_minus_density=recall('voxel3d','halving')-density_recall,
        voxel_owner_minus_native=recall('voxel3d','halving','tile')-recall('baseline','halving','tile'))
    matrices.update({a+'_halving_minus_four_start':recall(a,'halving')-recall(a,'four_start') for a in ARMS})
    matrices['pca_minus_native']=recall('pca2d','halving')-recall('baseline','halving')
    joined=np.concatenate(list(matrices.values()),axis=1);_,inverse=np.unique(groups,return_inverse=True)
    size=int(inverse.max())+1;sums=np.zeros((size,joined.shape[1]));np.add.at(sums,inverse,joined)
    counts=np.bincount(inverse);rng=np.random.default_rng(20261026);samples=[]
    for _ in range(10000):
        ix=rng.integers(0,size,size);samples.append(sums[ix].sum(0)/counts[ix].sum())
    samples=np.asarray(samples)
    for i,(name,delta) in enumerate(matrices.items()):
        draws=samples[:,6*i:6*(i+1)]
        contrasts[name]=dict(mean=delta.mean(0).tolist(),ci95=np.quantile(draws,[.025,.975],axis=0).T.tolist(),
            ci975=np.quantile(draws,[.0125,.9875],axis=0).T.tolist(),identity_families=size,resamples=10000)
    gate={}
    for name in ['voxel_minus_native','voxel_minus_density']:
        c=contrasts[name];gate[name]=dict(B15_mean=c['mean'][0]>=.001,B15_lower=c['ci975'][0][0]>0,
            other_five_lower=all(v[0]>=-.002 for v in c['ci95'][1:]))
    gate['owner_only_B15']=contrasts['voxel_owner_minus_native']['ci95'][0][0]>=-.002
    costs={a:read(BASE/a/'placement.json') for a in ARMS}
    immutable(REPORT,dict(status='complete',registration=bind(REG),records=records,contrasts=contrasts,
        gate=gate,recall_screen_passed=all(all(v.values()) if isinstance(v,dict) else v for v in gate.values()),
        density_2d_score=bind(density_path),reference_density=[dict(arm=c['arm'],report=c['density']) for c in reg['cases']],
        incremental_race_cost={a:{k:d[k] for k in ['method_worker_wall_seconds','method_CPU_seconds','mean_sweeps','mean_proposals']} for a,d in costs.items()},
        larger3d_fit_admitted=False,interpretation_scope=reg['limitations'],completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
