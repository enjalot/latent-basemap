"""R9: source-only tree proposals screened against the frozen R7 portfolio."""
from .common import *
from . import mst_windows_core as core
from .portfolio_probe import combine
from .adaptive_reference_core import allocate
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import numpy as np
import multiprocessing as mp
import time
import sys


REG=ROOT/'registrations/round09-mst-window-portfolio-v1.json'
OUT=ROOT/'reports/round09-mst-window-probe-v1.json'
QUAL=ROOT/'reports/mst-windows-qualification-v1.json'


def worker(args):
    graph_binding,registration,contract=args
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        start=time.monotonic();reg=read(registration);fit=read(reg['parent']['path']);p=read(fit['partition']['path'])
        n=fit['reference_count'];assert bind(graph_binding['path'])==graph_binding
        with np.load(graph_binding['path']) as a:rows,indices,gaps=core.prefix_distances(a['rows'],a['indices'],a['distances'],n)
        owner=np.load(p['owner']['path'],mmap_mode='r');parent=int(owner[rows[0]]);assert (owner[rows]==parent).all()
        world=np.asarray(np.load(fit['coordinates']['path'],mmap_mode='r')[rows],np.float64)
        ids=np.load(p['ids']['path'],mmap_mode='r')[rows]
        lo=np.load(p['lower']['path'],mmap_mode='r')[parent];hi=np.load(p['upper']['path'],mmap_mode='r')[parent]
        result={}
        for mode in reg['modes']:
            folder=Path(reg['work'])/mode/f'parent{parent:04d}';folder.mkdir(parents=True,exist_ok=True)
            rp=folder/'complete.json'
            if rp.exists():
                record=read(rp);assert record['contract']==contract and bind(record['arrays']['path'])==record['arrays'];result[mode]=record;continue
            nodes,options=core.proposals(world,indices,gaps,ids,lo,hi,reg['split_rule'],mode)
            arrays={'rows':rows};meta=[]
            for i,node in enumerate(nodes):
                for key in ['rows','coordinates','source_recall']:arrays[f'{key}_{i}']=node[key]
                m={k:v for k,v in node.items() if k not in ['rows','coordinates','source_recall']}
                m['lower']=m['lower'].tolist();m['upper']=m['upper'].tolist();meta.append(m)
            ap=folder/'nodes.npz';np.savez(ap,**arrays)
            record=dict(status='complete',parent=parent,population=len(rows),nodes=meta,options=options,arrays=bind(ap),
                source_graph=graph_binding,contract=contract,reference_only=True,mode=mode,
                worker_seconds=time.monotonic()-start,completed_utc=now())
            write(rp,record);result[mode]=record
        return result


def root_replay(families):
    names=list(families);witnesses=[]
    for i,root in enumerate(families[names[0]]):
        assert root['parent']==i and bind(root['arrays']['path'])==root['arrays']
        with np.load(root['arrays']['path']) as a:
            for name in names[1:]:
                record=families[name][i];assert record['source_graph']==root['source_graph']
                for key in ['score_sum','population','lower','upper','prefix_width']:
                    assert record['nodes'][0][key]==root['nodes'][0][key]
                assert bind(record['arrays']['path'])==record['arrays']
                with np.load(record['arrays']['path']) as b:
                    for key in ['rows','rows_0','coordinates_0','source_recall_0']:np.testing.assert_array_equal(a[key],b[key])
        witnesses.append(i)
    return witnesses


def run():
    start=time.monotonic();reg=read(REG);q=read(QUAL)
    assert reg['qualification']==bind(QUAL) and q['status']=='passed'
    for b in q['core_dependencies']:assert bind(b['path'])==b
    assert reg['producer']==bind(Path(__file__)) and bind(reg['parent']['path'])==reg['parent']
    fit=read(reg['parent']['path']);n=fit['reference_count'];assert n==reg['reference_count']==1000000
    assert fit['fitted_rows']==n and not fit['query_interactions']
    assert fit['query_rows_in_affinities']==fit['query_rows_in_repulsion']==0
    for key in ['coordinates','partition']:assert bind(fit[key]['path'])==fit[key]
    p=read(fit['partition']['path']);assert bind(p['ids']['path'])==p['ids']
    assert bind(reg['graph']['path'])==reg['graph'];g=read(reg['graph']['path']);assert g['partition']==fit['partition']
    work=Path(reg['work']);work.mkdir(parents=True,exist_ok=True)
    cp=work/'contract.json';immutable(cp,dict(registration=bind(REG),parent=reg['parent'],qualification=bind(QUAL),source=bind(Path(__file__))))
    families={mode:[] for mode in reg['modes']}
    tasks=[(b,str(REG),bind(cp)) for b in g['files']]
    with mp.get_context('spawn').Pool(reg['workers']) as pool:
        for j,result in enumerate(pool.imap_unordered(worker,tasks,chunksize=1),1):
            for mode in reg['modes']:families[mode].append(result[mode])
            if j%32==0:
                write(work/'progress.json',dict(completed=j,total=len(tasks),elapsed_seconds=time.monotonic()-start,updated_utc=now()))
                print('MST OWNERS',j,len(tasks),round(time.monotonic()-start,2),flush=True)
    statistics={}
    for mode in reg['modes']:
        families[mode].sort(key=lambda r:r['parent']);assert [r['parent'] for r in families[mode]]==list(range(p['realized_leaves']))
        path=work/mode/'complete.json'
        write(path,dict(status='complete',parent_fit=reg['parent'],records=families[mode],contract=bind(cp),
            reference_only_proposals_and_selection=True,query_coordinates_read_by_proposals=False,
            query_rows_in_partition_fit=0,qualification=bind(QUAL),source=bind(Path(__file__)),completed_utc=now()))
        statistics[mode]=bind(path)
    baseline={}
    for name,b in reg['baseline_statistics'].items():
        assert bind(b['path'])==b;v=read(b['path']);assert v['parent_fit']==reg['parent']
        assert v['reference_only_proposals_and_selection'] and not v['query_coordinates_read_by_proposals']
        baseline[name]=v['records']
    witnesses=root_replay({**baseline,**families});original=sum(r['population']**2 for r in baseline['metis'])/n
    base=combine(baseline);prior=read(reg['baseline_probe']['path']);assert bind(reg['baseline_probe']['path'])==reg['baseline_probe']
    records=[]
    for mode in reg['modes']:
        merged=combine({**baseline,mode:families[mode]})
        for arm,budget in reg['arms'].items():
            previous=allocate(base,n,budget,reg['loss_quantum'])
            old=next(a for a in prior['arms'] if a['arm']==arm)
            assert previous==old['portfolio']
            decision=allocate(merged,n,budget,reg['loss_quantum'])
            assert decision['loading_reduction']>=previous['loading_reduction']
            loading=original-decision['loading_reduction'];base_loading=original-previous['loading_reduction']
            improvement=1-loading/base_loading;selected=[]
            for record,choice in zip(merged,decision['choices']):
                option=record['options'][choice]
                selected.append(dict(parent=record['parent'],family=option['family'],original_option=option['original_option']))
            records.append(dict(mode=mode,arm=arm,budget=budget,portfolio=decision,baseline_portfolio=previous,
                selected=selected,original_reference_weighted_loading=original,baseline_reference_weighted_loading=base_loading,
                portfolio_reference_weighted_loading=loading,additional_relative_loading_reduction=improvement,
                proxy_admission_passed=budget>0 and improvement>=reg['source_admission_minimum_relative_loading_reduction']))
    immutable(OUT,dict(status='complete',registration=bind(REG),qualification=bind(QUAL),statistics=statistics,
        all_owner_roots_replayed_bitwise=witnesses,records=records,query_coordinates_read=False,query_truth_read=False,
        elapsed_seconds=time.monotonic()-start,completed_utc=now(),source=bind(Path(__file__)),
        interpretation='Source-proxy screen only. Each candidate adds one fixed proposal family to the unchanged METIS+PageRank portfolio. Source15 retention and recalled mass stay relative to the original parent. Eligibility is not independent-query success or a claim of exact complete-graph HDBSCAN.'))
    print(json.dumps([dict(mode=x['mode'],arm=x['arm'],gain=x['additional_relative_loading_reduction'],eligible=x['proxy_admission_passed']) for x in records]),flush=True)


def stage():
    old=read(ROOT/'registrations/round06-pagerank-best-basis-v1.json')
    prior=ROOT/'registrations/round07-source-portfolio-v1.json';portfolio=read(prior)
    evidence=ROOT/'reports/round07-portfolio-gate-v1.json';assert read(evidence)['status']=='complete'
    qualification=read(QUAL);assert qualification['status']=='passed'
    for b in qualification['core_dependencies']:assert bind(b['path'])==b
    immutable(REG,dict(status='registered',round=9,parent=old['parent'],graph=old['graph'],reference_count=1000000,
        baseline_statistics=portfolio['statistics'],baseline_registration=bind(prior),baseline_probe=bind(portfolio['output']),
        evidence=bind(evidence),qualification=bind(QUAL),producer=bind(Path(__file__)),
        work=str(ROOT/'data/mst-window-proposals/reference1m-v1'),workers=4,modes=['euclidean','mutual_reachability'],
        arms=old['arms'],loss_quantum=old['loss_quantum'],query_methods=old['query_methods'],query_policy=old['query_policy'],
        split_rule={k:old['split_rule'][k] for k in ['max_depth','minimum','retention','tail']}|dict(tree_cut_candidates=16),
        source_admission_minimum_relative_loading_reduction=.01,
        query_transfer_gate=dict(minimum_additional_mean_loading_reduction_vs_portfolio=.01,
            parent_mean_loading_reduction_at_least=.05,parent_mean_coverage_loss_at_most=.02,
            paired_B15_lower_vs_parent_and_portfolio_at_least=-.002,
            paired_B2000_lower_vs_parent_and_portfolio_at_least=-.005),
        question='Do source-distance tree boundaries, especially density-adjusted ones, add useful owner-preserving cuts beyond the existing METIS/PageRank portfolio?',
        unusual_idea=dict(name='Mutual-reachability minimum-spanning forests from density cluster hierarchies',
            primary_sources=['https://hdbscan.readthedocs.io/en/latest/how_hdbscan_works.html','https://joss.theoj.org/papers/10.21105/joss.00205.pdf'],
            adaptation='Use max(core15_i,core15_j,d_ij) on the sparse symmetric source15 union; compare ordinary normalized-source Euclidean edges. Positive ordinal ranks retain exact-zero edges and break ties by stable IDs. This is neither a complete-graph MST nor HDBSCAN cluster-stability extraction.'),
        procedure='At each node, form a sparse forest from the exact reference-only source15 prefix. Propose the16 largest eligible linkage-edge subtree cuts and one deterministically balanced disconnected-component cut, if available. Rank by source15 conductance then loading benefit and stable IDs. Apply unchanged per-child retention/tail/minimum/exact-prefix gates, recurse depth2, pack isotropically and allocate the original positive source-loss budget. Each new family is added separately to the frozen two-family portfolio.',
        frozen_controls='Original parent,512 owner identities,original source15 proxy,depth2,minimum256,mean retention.90,tail.50,loss quantum and budgets. No query coordinates or outcomes enter boundary selection. References stay within original rectangles.',
        evaluation='Only source-eligible nonzero arms receive independent queries. Compare all six budgets, full-population FFR, loading/coverage tails, source excess, density, tissue and geometry against parent and matched existing portfolio. Preserve every failed arm. Four-million transfers require the frozen paired query gate; no automatic8M advance.',
        protected_roles_opened=False,registered_utc=now()))
    job('r09-mst-window-source-probe',[PYTHON,'-m',MODULE+'.mst_window_probe','run'],fit=True,
        seconds=600,threads=4,memory=8,disk=.6,outputs=[OUT],dependencies=[REG,QUAL,evidence],priority=38)
    validate(read(ROOT/'specs/r09-mst-window-source-probe.job.json'),read(ROOT/'campaign.json'))
    print('R9 registered: two fixed forest families, three source-loss budgets, four possible nonzero transfers')


if __name__=='__main__':{'stage':stage,'run':run}[sys.argv[1]]()
