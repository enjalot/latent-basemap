"""R10: source-only triangle-enriched PageRank additions to the frozen R7 portfolio."""
from .common import *
from . import motif_windows_core as core
from .adaptive_reference_core import reference_prefix, allocate
from .portfolio_probe import combine
from .mst_window_probe import root_replay
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import multiprocessing as mp
import numpy as np
import time
import sys


REG = ROOT/'registrations/round10-motif-window-portfolio-v1.json'
OUT = ROOT/'reports/round10-motif-window-probe-v1.json'
QUAL = ROOT/'reports/motif-windows-qualification-v1.json'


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
            arrays=bind(ap),source_graph=graph_binding,contract=contract,reference_only=True,mode='triangle',
            worker_seconds=time.monotonic()-start,completed_utc=now())
        write(rp,record); return record


def run():
    start = time.monotonic(); reg = read(REG); qualification = read(QUAL)
    assert reg['producer'] == bind(Path(__file__)) and reg['qualification'] == bind(QUAL)
    assert qualification['status'] == 'passed'
    for b in qualification['core_dependencies'] + reg['screen_dependencies']: assert bind(b['path']) == b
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
                print('MOTIF OWNERS',len(records),len(g['files']),round(time.monotonic()-start,2),flush=True)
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
    witnesses = root_replay(dict(baseline,triangle=records))
    original = sum(r['population']**2 for r in records)/n
    base = combine(baseline); merged = combine(dict(baseline,triangle=records))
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
        arms.append(dict(mode='triangle',arm=arm,budget=budget,portfolio=decision,baseline_portfolio=previous,
            selected=selected,original_reference_weighted_loading=original,baseline_reference_weighted_loading=base_loading,
            portfolio_reference_weighted_loading=loading,additional_relative_loading_reduction=gain,
            proxy_admission_passed=budget>0 and gain>=reg['source_admission_minimum_relative_loading_reduction']))
    immutable(OUT,dict(status='complete',registration=bind(REG),qualification=bind(QUAL),statistics=dict(triangle=bind(sp)),
        all_owner_roots_replayed_bitwise=witnesses,records=arms,query_coordinates_read=False,query_truth_read=False,
        source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now(),
        interpretation='Source-only candidate-superset screen. All edges retain unit weight; triangle co-occurrence adds weight. Conductance is measured in that mixture, while retention and source loss remain on the original source15 identities. No local-push complexity or independent-query quality guarantee.'))
    print(json.dumps([dict(arm=r['arm'],gain=r['additional_relative_loading_reduction'],eligible=r['proxy_admission_passed']) for r in arms]),flush=True)


def stage():
    prior = ROOT/'registrations/round07-source-portfolio-v1.json'; portfolio = read(prior)
    ppr = read(ROOT/'registrations/round06-pagerank-best-basis-v1.json')
    predecessor = ROOT/'reports/round09-mst-window-probe-v1.json'; evidence = read(predecessor)
    assert evidence['status'] == 'complete' and not any(r['proxy_admission_passed'] for r in evidence['records'])
    assert read(QUAL)['status'] == 'passed'
    for b in read(QUAL)['core_dependencies']: assert bind(b['path']) == b
    gates = read(ROOT/'registrations/round09-mst-window-portfolio-v1.json')['query_transfer_gate']
    immutable(REG,dict(status='registered',round=10,parent=ppr['parent'],graph=ppr['graph'],reference_count=1000000,
        baseline_registration=bind(prior),baseline_statistics=portfolio['statistics'],baseline_probe=bind(portfolio['output']),
        predecessor_evidence=bind(predecessor),qualification=bind(QUAL),producer=bind(Path(__file__)),
        screen_dependencies=[bind(Path(__file__).with_name(name)) for name in ['portfolio_probe.py','mst_window_probe.py','adaptive_reference_core.py']],
        work=str(ROOT/'data/motif-window-proposals/reference1m-v1'),workers=4,modes=['triangle'],seed=ppr['seed'],
        arms=ppr['arms'],loss_quantum=ppr['loss_quantum'],split_rule=ppr['split_rule'],
        query_methods=ppr['query_methods'],query_policy=ppr['query_policy'],query_transfer_gate=gates,
        source_admission_minimum_relative_loading_reduction=.01,
        question='After distance and density-linkage trees fail to add useful cuts, can triadic neighborhood cohesion improve the PageRank proposal family?',
        unusual_idea=dict(name='Motif-enriched local graph clustering',
            primary_sources=['https://snap.stanford.edu/mappr/index.html','https://doi.org/10.1145/3097983.3098069','https://snap.stanford.edu/higher-order/index.html'],
            adaptation='For binary symmetric source15 adjacency A, use W=A+A elementwise(A@A). Every source edge remains positive; its triangle count adds weight. Reuse the existing lazy PageRank power iterations and sweep proposals. This is an edge-plus-triangle conductance mixture, not pure motif conductance or the MAPPR local-push implementation.'),
        frozen_controls='Original parent coordinates and512 owner identities; same restart values,seeds,16 prefixes per sweep,depth2,minimum256,retention.90,tail.50,exact-prefix requirement,packing,original-parent source15 proxy,loss quantum andthree loss budgets. The only added family changes the source graph weights.',
        admission='Add the single triangle-weighted family to the frozen R7 METIS/PageRank portfolio. Require at least1% additional source-proxy loading reduction before independent-query evaluation. The unchanged paired parent/portfolio query gates determine4M eligibility. Do not advance by selecting a new loss budget or a graph-weight coefficient.',
        protected_roles_opened=False,registered_utc=now()))
    identifier = 'r10-motif-window-source-probe'
    job(identifier,[PYTHON,'-m',MODULE+'.motif_window_probe','run'],fit=True,
        seconds=600,threads=4,memory=8,disk=.4,outputs=[OUT],dependencies=[REG,QUAL,predecessor],priority=38)
    validate(read(ROOT/'specs'/(identifier+'.job.json')),read(ROOT/'campaign.json'))
    print('R10 registered: one triangle-enriched family, three fixed source-loss budgets')


if __name__=='__main__': {'stage':stage,'run':run}[sys.argv[1]]()
