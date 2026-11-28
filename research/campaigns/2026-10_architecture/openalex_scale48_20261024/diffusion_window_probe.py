"""R17: filtered source-graph cuts beyond all four existing window families."""
from .common import *
from . import diffusion_windows_core as core
from . import adaptive_reference as task_core
from .adaptive_reference_core import allocate
from .portfolio_probe import combine
from .mst_window_probe import root_replay
from .stage_benchmarks import job
from types import FunctionType
import multiprocessing as mp
import numpy as np
import sys
import time

REG=ROOT/'registrations/round17-diffusion-window-portfolio-v1.json'
QUAL=ROOT/'reports/diffusion-windows-qualification-v1.json'
OUT=ROOT/'reports/round17-diffusion-window-probe-v1.json'


def worker(args):
    namespace=dict(task_core.task.__globals__,proposals=core.proposals)
    fn=FunctionType(task_core.task.__code__,namespace)
    assert fn.__code__ is task_core.task.__code__
    return fn(args)


def run():
    start=time.monotonic();reg=read(REG);q=read(QUAL)
    assert reg['source']==bind(Path(__file__)) and reg['qualification']==bind(QUAL)
    assert q['status']=='passed' and q['core']==bind(core.__file__)
    for b in [*q['core_dependencies'],*reg['worker_dependencies']]:assert bind(b['path'])==b
    assert bind(reg['parent']['path'])==reg['parent'];fit=read(reg['parent']['path']);n=fit['reference_count']
    assert n==fit['fitted_rows']==reg['reference_count']==1000000 and not fit['query_interactions']
    assert fit['query_rows_in_affinities']==fit['query_rows_in_repulsion']==0
    for key in ['coordinates','partition']:assert bind(fit[key]['path'])==fit[key]
    assert bind(reg['graph']['path'])==reg['graph'];g=read(reg['graph']['path']);assert g['partition']==fit['partition']
    work=Path(reg['work']);work.mkdir(parents=True,exist_ok=True);cp=work/'contract.json'
    immutable(cp,dict(registration=bind(REG),parent=reg['parent'],qualification=bind(QUAL),source=bind(Path(__file__))))
    tasks=[(b,fit['coordinates'],fit['partition']['path'],str(REG),str(work),bind(cp)) for b in g['files']]
    records=[]
    with mp.get_context('spawn').Pool(reg['workers']) as pool:
        for record in pool.imap_unordered(worker,tasks,chunksize=1):
            records.append(record)
            if len(records)%32==0:
                write(work/'progress.json',dict(completed=len(records),total=len(tasks),elapsed_seconds=time.monotonic()-start,updated_utc=now()))
                print('DIFFUSION SOURCE OWNERS',len(records),len(tasks),round(time.monotonic()-start,2),flush=True)
    records.sort(key=lambda r:r['parent']);assert [r['parent'] for r in records]==list(range(512))
    assert sum(r['population'] for r in records)==n
    sp=work/'complete.json';immutable(sp,dict(status='complete',parent_fit=reg['parent'],records=records,contract=bind(cp),
        reference_only_proposals_and_selection=True,query_coordinates_read_by_proposals=False,query_rows_in_partition_fit=0,
        qualification=bind(QUAL),source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    families={}
    for family,b in reg['existing_statistics'].items():
        assert bind(b['path'])==b;r=read(b['path']);assert r['parent_fit']==reg['parent']
        assert r['reference_only_proposals_and_selection'] and not r['query_coordinates_read_by_proposals']
        families[family]=r['records']
    witnesses=root_replay(dict(families,diffusion=records))
    old=combine({k:families[k] for k in ['metis','pagerank']});extended=combine(families)
    augmented=combine(dict(families,diffusion=records));original=sum(r['population']**2 for r in records)/n
    prior=read(reg['original_portfolio_probe']['path']);assert bind(reg['original_portfolio_probe']['path'])==reg['original_portfolio_probe']
    results=[]
    for arm,budget in reg['arms'].items():
        old_decision=allocate(old,n,budget,reg['loss_quantum'])
        assert old_decision==next(r for r in prior['arms'] if r['arm']==arm)['portfolio']
        extended_decision=allocate(extended,n,budget,reg['loss_quantum'])
        augmented_decision=allocate(augmented,n,budget,reg['loss_quantum'])
        assert augmented_decision['loading_reduction']>=extended_decision['loading_reduction']>=old_decision['loading_reduction']
        for mode,collection,decision,baseline in [
            ('extended',extended,extended_decision,old_decision),
            ('diffusion',augmented,augmented_decision,extended_decision)]:
            loading=original-decision['loading_reduction'];baseline_loading=original-baseline['loading_reduction']
            selected=[]
            for r,choice in zip(collection,decision['choices']):
                option=r['options'][choice];selected.append(dict(parent=r['parent'],family=option['family'],original_option=option['original_option']))
            gain=1-loading/baseline_loading
            results.append(dict(mode=mode,arm=arm,budget=budget,portfolio=decision,baseline_portfolio=baseline,
                selected=selected,original_reference_weighted_loading=original,
                baseline_reference_weighted_loading=baseline_loading,portfolio_reference_weighted_loading=loading,
                additional_relative_loading_reduction=gain,
                relative_loading_reduction_vs_original_R7=1-loading/(original-old_decision['loading_reduction']),
                proxy_admission_passed=budget>0 and gain>=reg['source_admission_minimum_relative_loading_reduction']))
    immutable(OUT,dict(status='complete',registration=bind(REG),qualification=bind(QUAL),
        statistics=dict(reg['existing_statistics'],diffusion=bind(sp)),records=results,
        all_owner_roots_replayed_bitwise=witnesses,query_coordinates_read=False,query_truth_read=False,
        original_R7_allocations_replayed_bitwise=True,source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now(),
        interpretation='The extended arm combines four existing families. Diffusion is compared against that stronger control at identical loss budgets. A source-only loading proxy cannot establish independent-query retrieval or loading.'))
    print(json.dumps([dict(mode=r['mode'],arm=r['arm'],gain=r['additional_relative_loading_reduction'],eligible=r['proxy_admission_passed']) for r in results]),flush=True)


def stage():
    q=read(QUAL);assert q['status']=='passed' and q['core']==bind(core.__file__)
    for b in q['core_dependencies']:assert bind(b['path'])==b
    priorp=ROOT/'registrations/round07-source-portfolio-v1.json';prior=read(priorp)
    ppr=read(ROOT/'registrations/round06-pagerank-best-basis-v1.json');statistics=dict(prior['statistics']);evidence=[]
    for number,family,stem in [(10,'triangle','motif'),(13,'flow','flow')]:
        p=ROOT/'reports'/f'round{number:02d}-{stem}-window-probe-v1.json';d=read(p)
        b=d['statistics'][family];assert read(b['path'])['parent_fit']==prior['parent'];statistics[family]=b
        gate=ROOT/'reports'/f'round{number:02d}-{stem}-window-query-gate-v1.json';g=read(gate)
        assert any(r['four_million_transfer_gate'] for r in g['records']);evidence.extend([bind(p),bind(gate)])
    rule=dict(ppr['split_rule'],diffusion_times=[4,32],diffusion_probes=4,prefixes_per_sweep=16)
    immutable(REG,dict(status='registered',round=17,parent=prior['parent'],graph=ppr['graph'],reference_count=1000000,
        existing_statistics=statistics,original_portfolio_probe=bind(prior['output']),original_portfolio_registration=bind(priorp),
        predecessor_evidence=evidence,qualification=bind(QUAL),source=bind(Path(__file__)),
        worker_dependencies=[bind(Path(__file__).with_name(name+'.py')) for name in ['adaptive_reference','portfolio_probe','mst_window_probe','adaptive_reference_core']],
        work=str(ROOT/'data/diffusion-window-proposals/reference1m-v1'),workers=4,seed=ppr['seed'],
        split_rule=rule,arms=ppr['arms'],loss_quantum=ppr['loss_quantum'],query_methods=ppr['query_methods'],
        modes=['extended','diffusion'],source_admission_minimum_relative_loading_reduction=.01,
        question='Do multiscale filtered source-graph probes add useful tile splits beyond METIS,PageRank,triangle weighting andflow refinement?',
        motivation='Triangle andflow each pass independent1M gates. Their complementary source proposals should be a joint control before attributing new gains to another candidatefamily.',
        source_policy='Extended combines the four existing families andmust lower source-loading1% beyond originalR7. Diffusion adds one family andmust lower it1% beyond the four-family control. Same .0005/.001positive rank-loss budgets;zero-budget diagnostic never advances.',
        query_policy='Materialize every source-passing nonzeroarm; ifdiffusion passes,also evaluate its same-budget extended control even if thatcontrolfails its ownsourcegate. Allthree existing independent query predictors,withgeometryprimary. Report alls ixrecall/FFR budgets,sourceexcess,tilecoverage/loading,density,shape,correctedfog,broadgeometry,purity andcost.',
        query_transfer_gate=dict(minimum_additional_mean_loading_reduction_vs_matching_control=.01,
            paired_B15_lower_vs_parent_originalR7_and_matching_control=-.002,
            paired_B2000_lower_vs_parent_originalR7_and_matching_control=-.005,
            maximum_parent_mean_coverage_loss=.02,minimum_parent_mean_loading_reduction=.05),
        transfer='Every passing1M policy transfers to4M projection references regardless of its new source-only gain; retain samebudget,families,depth,source rules andquerymetrics. Noautomatic8M extension.',
        unusual_idea=dict(name='Level sets of graph-filtered random probes',
            sources=['https://arxiv.org/abs/0912.3848','https://epubs.siam.org/doi/10.1137/0611030'],
            literature='Spectral graph filtering applies matrix functions of a graph Laplacian; classical spectral separators connect graph modes to sparse-matrix partitioning.',
            adaptation='Four fixed signed probes,projected off the global stationary vector,under H^4 andH^32 for H=(I+D^-1/2AD^-1/2)/2. Degree-corrected signals generate stable conductance sweeps,with original coverage/prefix gates andbest-basis allocation.',
            limitation='This is a lazy-diffusion polynomial adaptation,not the graph-wavelet transform,an exact continuous heat kernel,or an implementation of the cited separator algorithm. No spectral separator guarantee is claimed.'),
        resource_policy='OneCPU-only source probe:600seconds,fourthreads,4GiB,.2GiBdisk. Originalcampaigncapsandcanonicalbenchmark priorities remain.',
        protected_roles_opened=False,registered_utc=now()))
    job('r17-diffusion-window-probe',[PYTHON,'-m',MODULE+'.diffusion_window_probe','run'],fit=True,
        seconds=600,threads=4,memory=4,disk=.2,outputs=[OUT],dependencies=[REG,QUAL],priority=54)
    print('R17 registered against the four-family control before source orquery outcomes.',flush=True)


if __name__=='__main__':{'stage':stage,'run':run}[sys.argv[1]]()
