"""R13: source-only bounded flow-corridor additions to the frozen R7 portfolio."""
from .common import *
from . import flow_windows_core as core
from .adaptive_reference_core import reference_prefix, allocate
from .portfolio_probe import combine
from .mst_window_probe import root_replay
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import multiprocessing as mp
import numpy as np
import time
import sys
import scipy


REG = ROOT/'registrations/round13-flow-window-portfolio-v1.json'
OUT = ROOT/'reports/round13-flow-window-probe-v1.json'
QUAL = ROOT/'reports/flow-windows-qualification-v1.json'


def worker(args):
    graph_binding, contract = args
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        start = time.monotonic(); reg = read(REG); fit = read(reg['parent']['path']); p = read(fit['partition']['path'])
        n = fit['reference_count']; assert bind(graph_binding['path']) == graph_binding
        with np.load(graph_binding['path']) as a: rows, indices = reference_prefix(a['rows'],a['indices'],n)
        owner = np.load(p['owner']['path'],mmap_mode='r'); parent = int(owner[rows[0]])
        assert (owner[rows] == parent).all()
        folder = Path(reg['work'])/f'parent{parent:04d}'; folder.mkdir(parents=True,exist_ok=True)
        rp = folder/'complete.json'
        if rp.exists():
            record = read(rp); assert record['contract'] == contract and bind(record['arrays']['path']) == record['arrays']
            return record
        world = np.asarray(np.load(fit['coordinates']['path'],mmap_mode='r')[rows],np.float64)
        lo = np.load(p['lower']['path'],mmap_mode='r')[parent]; hi = np.load(p['upper']['path'],mmap_mode='r')[parent]
        nodes, options = core.proposals(world,indices,lo,hi,reg['split_rule'],reg['seed']+parent*17)
        arrays = dict(rows=rows); metadata = []
        for i,node in enumerate(nodes):
            for key in ['rows','coordinates','source_recall']: arrays[f'{key}_{i}'] = node[key]
            m = {k:v for k,v in node.items() if k not in ['rows','coordinates','source_recall']}
            m['lower'] = m['lower'].tolist(); m['upper'] = m['upper'].tolist(); metadata.append(m)
        ap = folder/'nodes.npz'; np.savez(ap,**arrays)
        record = dict(status='complete',parent=parent,population=len(rows),nodes=metadata,options=options,
            arrays=bind(ap),source_graph=graph_binding,contract=contract,reference_only=True,mode='flow',
            worker_seconds=time.monotonic()-start,completed_utc=now())
        write(rp,record); return record


def run():
    start = time.monotonic(); reg = read(REG); qualification = read(QUAL)
    assert scipy.__version__ == reg['scipy_version']
    assert reg['producer'] == bind(Path(__file__)) and reg['qualification'] == bind(QUAL)
    assert qualification['status'] == 'passed'
    for b in [qualification['core'],qualification['hierarchy'],*qualification['vendor'],*reg['screen_dependencies']]: assert bind(b['path']) == b
    assert bind(reg['parent']['path']) == reg['parent']; fit = read(reg['parent']['path'])
    n = fit['reference_count']; assert n == fit['fitted_rows'] == reg['reference_count'] == 1000000
    assert not fit['query_interactions'] and fit['query_rows_in_affinities'] == fit['query_rows_in_repulsion'] == 0
    for key in ['coordinates','partition']: assert bind(fit[key]['path']) == fit[key]
    assert bind(reg['graph']['path']) == reg['graph']; g = read(reg['graph']['path'])
    assert g['partition'] == fit['partition']
    work = Path(reg['work']); work.mkdir(parents=True,exist_ok=True)
    cp = work/'contract.json'; immutable(cp,dict(registration=bind(REG),parent=reg['parent'],qualification=bind(QUAL),source=bind(Path(__file__))))
    records = []
    with mp.get_context('spawn').Pool(reg['workers']) as pool:
        for record in pool.imap_unordered(worker,[(b,bind(cp)) for b in g['files']],chunksize=1):
            records.append(record)
            if len(records)%32 == 0:
                write(work/'progress.json',dict(completed=len(records),total=len(g['files']),elapsed_seconds=time.monotonic()-start,updated_utc=now()))
                print('FLOW OWNERS',len(records),len(g['files']),round(time.monotonic()-start,2),flush=True)
    records.sort(key=lambda r:r['parent']); assert [r['parent'] for r in records] == list(range(512))
    sp = work/'complete.json'
    write(sp,dict(status='complete',parent_fit=reg['parent'],records=records,contract=bind(cp),
        reference_only_proposals_and_selection=True,query_coordinates_read_by_proposals=False,query_rows_in_partition_fit=0,
        qualification=bind(QUAL),source=bind(Path(__file__)),completed_utc=now()))
    baseline = {}
    for family,b in reg['baseline_statistics'].items():
        assert bind(b['path']) == b; r = read(b['path']); assert r['parent_fit'] == reg['parent']
        assert r['reference_only_proposals_and_selection'] and not r['query_coordinates_read_by_proposals']
        baseline[family] = r['records']
    witnesses = root_replay(dict(baseline,flow=records))
    original = sum(r['population']**2 for r in records)/n
    base = combine(baseline); merged = combine(dict(baseline,flow=records))
    assert bind(reg['baseline_probe']['path']) == reg['baseline_probe']; prior = read(reg['baseline_probe']['path'])
    arms = []
    for arm,budget in reg['arms'].items():
        previous = allocate(base,n,budget,reg['loss_quantum'])
        assert previous == next(r for r in prior['arms'] if r['arm'] == arm)['portfolio']
        decision = allocate(merged,n,budget,reg['loss_quantum'])
        assert decision['loading_reduction'] >= previous['loading_reduction']
        loading = original-decision['loading_reduction']; base_loading = original-previous['loading_reduction']
        gain = 1-loading/base_loading
        selected = []
        for record,choice in zip(merged,decision['choices']):
            option = record['options'][choice]
            selected.append(dict(parent=record['parent'],family=option['family'],original_option=option['original_option']))
        arms.append(dict(mode='flow',arm=arm,budget=budget,portfolio=decision,baseline_portfolio=previous,
            selected=selected,original_reference_weighted_loading=original,baseline_reference_weighted_loading=base_loading,
            portfolio_reference_weighted_loading=loading,additional_relative_loading_reduction=gain,
            proxy_admission_passed=budget>0 and gain>=reg['source_admission_minimum_relative_loading_reduction']))
    immutable(OUT,dict(status='complete',registration=bind(REG),qualification=bind(QUAL),statistics=dict(flow=bind(sp)),
        all_owner_roots_replayed_bitwise=witnesses,records=arms,query_coordinates_read=False,query_truth_read=False,
        source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now(),
        interpretation='Source-only candidate-superset screen. One size-bounded flow corridor refines each original METIS proposal; exact minimum cuts must strictly improve the original weighted edge cut. Source15 retention and rank-loss budgets remain fixed. This proxy is not observed query loading or an independent-query quality guarantee.'))
    print(json.dumps([dict(arm=r['arm'],gain=r['additional_relative_loading_reduction'],eligible=r['proxy_admission_passed']) for r in arms]),flush=True)


def stage():
    prior=ROOT/'registrations/round07-source-portfolio-v1.json'; portfolio=read(prior)
    ppr=read(ROOT/'registrations/round06-pagerank-best-basis-v1.json')
    predecessor=ROOT/'reports/round12-volume-window-probe-v1.json'; evidence=read(predecessor)
    assert evidence['status']=='complete' and not evidence['query_truth_read'] and not evidence['query_coordinates_read']
    assert not any(r['proxy_admission_passed'] for r in evidence['records'])
    closed=ROOT/'reports/round12-volume-window-query-gate-v1.json'
    assert read(closed)['no_query_evaluations_or_4m_transfers']
    q=read(QUAL); assert q['status']=='passed'
    for b in [q['core'],q['hierarchy'],*q['vendor']]:assert bind(b['path'])==b
    gates=read(ROOT/'registrations/round09-mst-window-portfolio-v1.json')['query_transfer_gate']
    dependencies=[Path(__file__).with_name(name) for name in ['portfolio_probe.py','mst_window_probe.py','adaptive_reference_core.py']]
    dependencies += [REPO/'experiments/openalex_windows_20261024'/name for name in ['atlas_partition_v2.py','slot_swap.py','adaptive_defect_core.py','joint_adaptive_core.py']]
    import scipy
    immutable(REG,dict(status='registered',round=13,parent=ppr['parent'],graph=ppr['graph'],reference_count=1000000,
        baseline_registration=bind(prior),baseline_statistics=portfolio['statistics'],baseline_probe=bind(portfolio['output']),
        predecessor_evidence=bind(predecessor),predecessor_closure=bind(closed),
        qualification=bind(QUAL),producer=bind(Path(__file__)),screen_dependencies=[bind(p) for p in dependencies],
        work=str(ROOT/'data/flow-window-proposals/reference1m-v1'),workers=4,modes=['flow'],seed=ppr['seed'],
        arms=ppr['arms'],loss_quantum=ppr['loss_quantum'],split_rule=ppr['split_rule'],
        query_methods=ppr['query_methods'],query_policy=ppr['query_policy'],query_transfer_gate=gates,
        source_admission_minimum_relative_loading_reduction=.01,scipy_version=scipy.__version__,
        question='The boundary-volume objective adds only about 0.08% source loading reduction. Can coordinated cut refinement supply better split proposals than changing the objective?',
        unusual_idea=dict(name='Flow-based local refinement from parallel graph partitioning',
            primary_sources=['https://arxiv.org/pdf/1012.0006','https://doi.org/10.1007/978-3-642-23719-5_40'],
            adaptation='After each original METIS bipartition, select one deterministic boundary corridor with gain-ordered BFS. The maximum child population is min(N-minimum,ceil(1.15*N/2)); free rows on either side cannot exceed the opposite side remaining capacity. Contract every fixed row into its original terminal, solve the integer Dinic max-flow and recover the residual minimum cut. Accept only a strict original-edge-cut decrease. All corridor assignments obey the same population bounds. This is not KaFFPa execution, adaptive corridor expansion or a most-balanced-minimum-cut search.'),
        frozen_controls='Original parent coordinates and 512 owners; original METIS seed and options, depth2, minimum256, retention.90, tail.50, exact source prefixes, packing, original-parent source15 proxy, loss quantum and all three budgets. The new family adds one coordinated refinement of the original METIS cut.',
        prior_distinctions='Algebraic-distance weights were already tried in the previous campaign and did not improve loading; they are not rerun as a new method. R10 query results remain pending. R11 moves only three queries and cannot reach its frozen mean-gain threshold, with its exact global scoring still queued. This independent source screen retains the accepted R7 baseline.',
        admission='Add one flow family to the frozen R7 METIS/PageRank portfolio; require at least 1% additional source loading reduction before query evaluation. Apply unchanged parent/portfolio query gates for 4M eligibility.',
        protected_roles_opened=False,registered_utc=now()))
    identifier='r13-flow-window-source-probe'
    job(identifier,[PYTHON,'-m',MODULE+'.flow_window_probe','run'],fit=True,
        seconds=600,threads=4,memory=8,disk=.4,outputs=[OUT],dependencies=[REG,QUAL,predecessor,closed],priority=39)
    validate(read(ROOT/'specs'/(identifier+'.job.json')),read(ROOT/'campaign.json'))
    print('R13 registered: bounded flow refinement, three fixed source-loss budgets')


if __name__=='__main__': {'stage':stage,'run':run}[sys.argv[1]]()
