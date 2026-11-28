"""Independent planar query-cell proposals on the fixed1M reference map."""
from .common import *
from .reference_queries import context
from .query_cells_core_v2 import improve
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
import multiprocessing as mp
import numpy as np
import time
import sys


REG = ROOT/'registrations/round11-query-cells-v2.json'
METHOD = 'querycells24_ties_v2'
CONTROL = 'querylines8_s2'
PANEL = 'heldout-1000000'
OUT = ROOT/'reports/round11-query-cells-gate-v2.json'


def initializer():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def task(args):
    rows,points,positive,initial,center,radius,lower,upper = args
    result = []; values = []; details = []
    for i,row in enumerate(rows):
        coordinate,after,before,detail = improve(points,positive[i],initial[i],center[i],radius[i],lower[i],upper[i],validate_all=int(row) in [0,2048,4095])
        result.append(coordinate); values.append([before,after]); details.append(detail)
    return rows,np.asarray(result),np.asarray(values),details


def run():
    start = time.monotonic(); reg = read(REG); name = reg['parent_name']
    assert reg['producer'] == bind(Path(__file__))
    qual = read(reg['qualification']['path']); assert bind(reg['qualification']['path']) == reg['qualification']
    assert qual['status'] == 'passed' and qual['core'] == bind(Path(__file__).with_name('query_cells_core_v2.py'))
    assert bind(qual['scorer']['path']) == qual['scorer']
    _,_,fp,fit,p,world,anchors = context(name); assert bind(fp) == reg['parent_fit']
    prep_path = ROOT/'data/reference-only-queries'/name/'complete.json'; prep = read(prep_path)
    assert prep['fit'] == bind(fp); arrays = {}
    for key in ['lower','upper','scale']:
        b = prep['arrays'][key]; assert bind(b['path']) == b; arrays[key] = np.load(b['path'])
    def placement(binding):
        assert bind(binding['path']) == binding; r = read(binding['path'])
        assert r['fit'] == bind(fp) and r['bitwise_independent_requests']
        b = r['coordinates']; assert bind(b['path']) == b; return np.load(b['path'])
    initial = placement(reg['baseline_placement']); center = placement(reg['center_placement'])
    n = fit['reference_count']; assert n == 1000000
    owner = np.load(p['owner']['path']); qowner = owner[n:]; owner = owner[:n]
    counts = np.bincount(owner); begins = np.r_[0,np.cumsum(counts)[:-1]]; order = np.argsort(owner,kind='stable')
    tasks = []; witnesses = []
    for cell in np.unique(qowner):
        qrows = np.flatnonzero(qowner==cell); refs = order[begins[cell]:begins[cell]+counts[cell]]
        points = np.asarray(world[refs])
        for first in range(0,len(qrows),16):
            rows = qrows[first:first+16]
            args = (rows,points,np.asarray(world[anchors[rows]]),initial[rows],center[rows],arrays['scale'][rows],arrays['lower'][rows],arrays['upper'][rows])
            tasks.append(args)
            for i,row in enumerate(rows):
                if row in [0,2048,4095]: witnesses.append((args,i))
    result = np.empty((4096,2)); proxy = np.empty((4096,2)); seen = np.zeros(4096,bool); details = [None]*4096
    with mp.get_context('spawn').Pool(4,initializer=initializer) as pool:
        for j,(rows,coordinates,values,records) in enumerate(pool.imap_unordered(task,tasks,chunksize=1)):
            assert not seen[rows].any(); seen[rows]=True; result[rows]=coordinates; proxy[rows]=values
            for row,record in zip(rows,records): details[row]=record
            if j%64==0: print('QUERY CELLS',int(seen.sum()),4096,round(time.monotonic()-start,2),flush=True)
    assert seen.all() and (proxy[:,1]>=proxy[:,0]).all()
    for args,i in reversed(witnesses):
        row = int(args[0][i]); single=(np.array([row]),args[1],*[v[i:i+1] for v in args[2:]])
        check = task(single)
        np.testing.assert_array_equal(check[1][0],result[row]); np.testing.assert_array_equal(check[2][0],proxy[row])
        assert check[3][0]==details[row]
        reverse = task((args[0][::-1],args[1],*[v[::-1] for v in args[2:]]))
        np.testing.assert_array_equal(reverse[1],result[args[0][::-1]])
    assert bind(fit['coordinates']['path']) == fit['coordinates']
    audit = Rectangles(p).audit(initial,result)
    assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
    out = ROOT/'placements'/name/METHOD; out.mkdir(parents=True)
    cp = out/'dev_queries.00000000-4096.npy'; assert not cp.exists(); np.save(cp,result)
    pp = out/'source-proxy.f64.npy'; np.save(pp,proxy)
    diagnostics = out/'proposal-diagnostics.json'; immutable(diagnostics,dict(rows=details))
    immutable(cp.with_suffix('.json'),dict(status='complete',fit=bind(fp),coordinates=bind(cp),method=METHOD,
        query_interactions=False,all_evaluated_queries_fitted=False,shared_model_parameters_fitted=False,
        bitwise_independent_requests=True,independent_request_witnesses=[0,2048,4095],
        independent_single_and_reversed_requests_replayed=True,reference_coordinates_unchanged=True,containment=audit,
        baseline_placement=reg['baseline_placement'],trust_center=reg['center_placement'],
        source_proxy=bind(pp),proposal_diagnostics=bind(diagnostics),source_proxy_before=float(proxy[:,0].mean()),
        source_proxy_after=float(proxy[:,1].mean()),improved_queries=int((proxy[:,1]>proxy[:,0]).sum()),
        candidate_count_quantiles=np.quantile([d['candidates'] for d in details],[0,.5,.95,1]).tolist(),
        movement_over_trust_radius_quantiles=np.quantile(np.linalg.norm(result-center,axis=1)/arrays['scale'],[0,.5,.95,1]).tolist(),
        full_dense_before_and_after_replay_all_queries=True,all_candidate_dense_replay_witnesses=[0,2048,4095],
        selection_uses_global_evaluation_truth=False,qualification=reg['qualification'],registration=bind(REG),
        source=bind(Path(__file__)),core=qual['core'],elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print(json.dumps(dict(proxy_before=float(proxy[:,0].mean()),proxy_after=float(proxy[:,1].mean()),
        improved_queries=int((proxy[:,1]>proxy[:,0]).sum()),elapsed_seconds=time.monotonic()-start)),flush=True)


def readout():
    reg = read(REG); cp=ROOT/'reports/round11-query-cells-comparison-v2.json'; result=read(cp)
    assert result['status']=='complete' and len(result['records'])==1
    record=result['records'][0]; assert record['name']==METHOD
    tests=dict(mean_B15_gain=record['differences'][0]>=.001,
        paired_B15_lower=record['ci95'][0][0]>0,paired_B2000_lower=record['ci95'][2][0]>=-.005)
    immutable(OUT,dict(status='complete',registration=bind(REG),comparison=bind(cp),record=record,
        gate_components=tests,four_million_transfer_gate=all(tests.values()),
        interpretation='Exploratory public-development paired result. Source-proxy monotonicity does not imply global improvement. References and whole-reference density are unchanged. No independent confirmation or fit-seed claim.',
        protected_roles_opened=False,source=bind(Path(__file__)),completed_utc=now()))
    print(json.dumps(dict(B15_difference=record['differences'][0],B2000_difference=record['differences'][2],advance4m=all(tests.values()))))


def stage():
    name='reference1m-N2-fixed512-cold1000-fermi-u65536-s42'; fp=ROOT/'fits'/name/'fit.json'
    qual=ROOT/'reports/query-cells-qualification-v2.json'; assert read(qual)['status']=='passed'
    score_qual=ROOT/'reports/query-cells-score-adapter-qualification-v2.json'; assert read(score_qual)['status']=='passed'
    def placement(method):return ROOT/'placements'/name/method/'dev_queries.00000000-4096.json'
    baseline=ROOT/'scores'/name/CONTROL/PANEL/'summary.json'; assert read(baseline)['status']=='complete'
    immutable(REG,dict(status='registered',round=11,parent_name=name,parent_fit=bind(fp),query_methods=[METHOD],
        baseline_placement=bind(placement(CONTROL)),center_placement=bind(placement('micro_source10')),
        baseline_score=bind(baseline),qualification=bind(qual),score_qualification=bind(score_qual),
        producer=bind(Path(__file__)),proposal_tie_amendment=bind(ROOT/'registrations/round11-query-cells-tie-amendment-v2.json'),workers=4,reference_count=1000000,query_count=4096,
        prior_evidence=bind(ROOT/'reports/round04-query-lines-comparison-v1.json'),
        question='Can bounded planar rank-cell samples escape line-search plateaus without moving any reference?',
        procedure='Start from the fixed two-sweep line result. Normalize the existing trust ball to unit radius. Keep source-positive/reference bisectors that intersect it and whose positive has uncertain top15 membership. Deduplicate exact line coefficients and select at most24 closest to the current query position, using fixed source/reference ordering for ties. Split an inscribed32-gon clipped to the existing tile into convex faces; discard normalized area<=1e-14. Score each face vertex-mean plus the unchanged baseline against all owner references with fractional ties. Accept only exact strict source-proxy improvement.',
        trust='Same ball of one owner-median map15 radius around micro_source10, same immutable owner bounds, no query interactions or shared fitting. The inscribed polygon covers only part of the ball; the baseline is always retained.',
        transfer_gate=dict(mean_B15_gain_at_least=.001,paired_B15_lower_greater_than=0,paired_B2000_lower_at_least=-.005),
        evaluation='All six global budgets, identity-family intervals and cohorts, source excess, tile loading/coverage and query geometry. Whole-reference density and tissue are reused only through identical bound reference coordinates. No4M or8M transfer without the fixed gate.',
        unusual_idea=dict(name='Planar arrangement face sampling from computational geometry',
            sources=['https://doc.cgal.org/latest/Arrangement_on_surface_2/index.html','https://doi.org/10.1109/TC.1982.1676031'],
            adaptation='Two-dimensional face proposals complement the previous one-dimensional bisector sweeps. This is a bounded24-line floating-point heuristic, not CGAL execution, a full order-k Voronoi diagram or a global optimality certificate.'),
        protected_roles_opened=False,registered_utc=now()))
    placed=placement(METHOD); scored=ROOT/'scores'/name/METHOD/PANEL/'summary.json'
    job('r11-query-cells-v2-1m',[PYTHON,'-m',MODULE+'.query_cells_v2','run'],seconds=600,threads=4,memory=8,disk=.03,
        outputs=[placed],dependencies=[REG,qual,baseline],priority=38)
    job('r11-query-cells-v2-score',[PYTHON,'-m',MODULE+'.query_cells_score_v2',name,METHOD],gpu=True,
        seconds=180,threads=4,memory=8,disk=.03,outputs=[scored],dependencies=[placed,score_qual],priority=23)
    for kind,module,output,threads,memory in [
        ('excess','source_excess',ROOT/'reports/source-excess'/name/(METHOD+'.json'),2,8),
        ('tile','tile_retrieval',ROOT/'tile-scores'/name/METHOD/PANEL/'summary.json',4,6)]:
        args=[scored,output] if kind=='excess' else [scored]
        job('r11-query-cells-v2-'+kind,[PYTHON,'-m',MODULE+'.'+module,*args],seconds=300,threads=threads,
            memory=memory,disk=.03,outputs=[output],dependencies=[scored],priority=31)
    cr=ROOT/'registrations/round11-query-cells-comparison-v2.json'; output=ROOT/'reports'/cr.name
    immutable(cr,dict(control=str(baseline),candidates={METHOD:str(scored)},output=str(output),parent_registration=bind(REG)))
    job('r11-query-cells-v2-comparison',[PYTHON,'-m',MODULE+'.reference_comparison',cr],seconds=300,threads=2,
        memory=6,disk=.02,outputs=[output],dependencies=[baseline,scored],priority=30)
    job('r11-query-cells-v2-readout',[PYTHON,'-m',MODULE+'.query_cells_v2','readout'],seconds=120,threads=1,
        memory=2,disk=.01,outputs=[OUT],dependencies=[output],priority=32)
    for p in (ROOT/'queue').glob('r11-query-cells-v2-*.json'):validate(read(read(p)['job']['path']),read(ROOT/'campaign.json'))
    print('R11 registered: one planar query-placement arm beyond the frozen line-search control')


if __name__=='__main__': {'stage':stage,'run':run,'readout':readout}[sys.argv[1]]()
