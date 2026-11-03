"""R20: per-row exact prefixes and a genuinely nested deeper PageRank tree."""
from .common import *
from . import ragged_prefix_core as core
from . import adaptive_reference as task_core
from .portfolio_probe import combine
from .adaptive_reference_core import allocate
from .mst_window_probe import root_replay
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from types import FunctionType
import multiprocessing as mp
import time
import sys

QUAL=ROOT/'reports/ragged-prefix-qualification-v1.json'
MASTER=ROOT/'registrations/round20-ragged-prefix-v1.json'


def paths(n):
    tag=f'{int(n)//1000000}m'
    return (ROOT/'registrations'/f'round20-ragged-window-{tag}-v1.json',
            ROOT/'reports'/f'round20-ragged-window-{tag}-probe-v1.json')


def metis_depth2(world,indices,lo,hi,rule,seed):
    return core.metis_proposals(world,indices,lo,hi,dict(rule,max_depth=2),seed)


def worker(item):
    family,args=item
    proposal=metis_depth2 if family=='ragged_metis2' else core.pagerank_proposals
    namespace=dict(task_core.task.__globals__,proposals=proposal)
    function=FunctionType(task_core.task.__code__,namespace)
    assert function.__code__ is task_core.task.__code__
    return family,function(args)


def validate_core():
    q=read(QUAL);assert q['status']=='passed' and q['core']==bind(core.__file__)
    for b in [*q['dependencies'],q['prior_diagnostic'],*q['metis_vendor']]:assert bind(b['path'])==b
    old=read(ROOT/'reports/adaptive-reference-qualification-v1.json')
    assert old['status']=='passed'
    for b in [old['core'],*old['core_dependencies'].values()]:assert bind(b['path'])==b
    portfolio=read(ROOT/'reports/portfolio-probe-qualification-v1.json')
    assert portfolio['status']=='passed'
    assert portfolio['core']==bind(Path(__file__).with_name('portfolio_probe.py'))
    assert portfolio['allocator']==bind(Path(__file__).with_name('adaptive_reference_core.py'))


def stage():
    validate_core()
    original=read(ROOT/'registrations/round17-diffusion-window-portfolio-v1.json')
    cases=[]
    for n,suffix in [(1000000,''),(4000000,'-4m')]:
        base_path=ROOT/'registrations'/f'round07-source-portfolio{suffix}-v1.json';base=read(base_path)
        pagerank_path=ROOT/'registrations'/f'round06-pagerank-best-basis{suffix}-v1.json';pagerank=read(pagerank_path)
        statistics=dict(base['statistics']);evidence=[]
        for family,stem,number in [('triangle','motif',10),('flow','flow',13)]:
            p=ROOT/'reports'/f'round{number:02d}-{stem}-window-probe{suffix}-v1.json'
            d=read(p);statistics[family]=d['statistics'][family];evidence.append(bind(p))
        assert base['parent']==pagerank['parent']
        graph=read(pagerank['graph']['path']);assert graph['partition']==read(base['parent']['path'])['partition']
        for b in statistics.values():
            assert bind(b['path'])==b;d=read(b['path']);assert d['parent_fit']==base['parent']
            assert d['reference_only_proposals_and_selection'] and not d['query_coordinates_read_by_proposals']
            assert all(r['source_graph']==graph['files'][r['parent']] for r in d['records'])
        rp,out=paths(n)
        cases.append(dict(reference_count=n,registration=str(rp),output=str(out),
            parent=base['parent'],graph=pagerank['graph'],existing_statistics=statistics,
            baseline_registration=bind(base_path),original_portfolio_probe=bind(base['output']),
            pagerank_registration=bind(pagerank_path),evidence=evidence))
    immutable(MASTER,dict(status='registered',round=20,source=bind(Path(__file__)),qualification=bind(QUAL),
        cases=cases,seed=original['seed'],workers=4,loss_quantum=original['loss_quantum'],
        arms=original['arms'],split_rule=dict(original['split_rule'],max_depth=3),
        query_methods=original['query_methods'],modes=['ragged2','ragged3'],
        source_admission_minimum_relative_loading_reduction=.01,
        question='Does retaining every row\'s available exact prefix remove an artificial hierarchy bottleneck, and does a third PageRank level add useful capacity?',
        inherited_evidence=bind(ROOT/'reports/hierarchy-prefix-audit-v1.json'),
        method='Retain variable-length ordered prefixes using a masked -1 tail. First self+15 remain valid; padding never counts in availability. Root prefix, source positives, coverage90%, tail50%, minimum256 and conservative loss allocation remain unchanged.',
        controls='Four existing families form the baseline. ragged2 adds ragged METIS depth2 and ragged PageRank capped atdepth2. ragged3 additionally permits the same PageRank tree atdepth3. Its shallower tree-cut options are retained exactly; no seed-dependent METIS depth change is attributed to depth.',
        source_policy='At each reference population, both positive budgets are screened: ragged2 must improve loading1% beyond the four-family control; ragged3 must improve1% beyond ragged2. Zero-budget rows are descriptive only. Retain every source result, including failures.',
        query_policy='At each scale evaluate source-passing nonzero policies. When ragged3 passes, also evaluate its same-budget ragged2 control even if thatcontrolfails its ownsourcegate. The four-family matched control is retained or materialized solely as a control. Allthree frozen predictors and six budgets, sourceexcess, tilecoverage/loading, density, shape, correctedfog, broadgeometry, purity andcost are reported.',
        query_transfer_gate=original['query_transfer_gate'],
        scaling_policy='Both source scales are committed before outcomes because prefix loss and minimum leafsize can hide depth benefits at1M. Four-million source-passing arms receive queries regardless of1M success. Every1M query-passing arm also receives4M queries regardless of its4M source gain. This is a prespecified joint-scale screen, not an out-of-sample1M-selected scale prediction. Noautomatic8M extension.',
        interpretation='The1M heldout and4M projection-prefix reference populations both use2M source support andnested512roots. Separate from canonical4M training or actual-support transfer.',
        unusual_idea=dict(name='Per-particle variable-length neighbor storage from molecular simulation',
            source='https://docs.lammps.org/Developer_par_neigh.html',
            literature='LAMMPS stores vectors of neighbors for each atom in incrementally allocated pages, supporting heterogeneous neighbor counts.',
            adaptation='Preserve each reference row\'s complete available ordered neighbor prefix after a split instead of shortening allrows to the minimum. The implementation uses a small masked dense buffer, not LAMMPS pages, Verlet skins, ghosts, atom migration or its linear-time neighbor builder.'),
        resources=dict(source_jobs=2,seconds_per_job=600,threads=4,memory_gib=[4,6],disk_gib=[.5,1.5],
            gpu_source_work=False,existing_campaign_caps_unchanged=True),
        source_dependencies=[bind(Path(__file__).with_name(name+'.py')) for name in ['adaptive_reference',
            'portfolio_probe','adaptive_reference_core','mst_window_probe']],
        protected_roles_opened=False,registered_utc=now()))
    master=read(MASTER)
    for case in cases:
        n=case['reference_count'];rp,out=paths(n)
        reg=dict(master,**case,source=bind(Path(__file__)),master=bind(MASTER),
            work=str(ROOT/'data/ragged-window-proposals'/f'reference{n//1000000}m-v1'))
        immutable(rp,reg)
        identifier=f'r20-ragged-window-{n//1000000}m-source-probe'
        job(identifier,[PYTHON,'-m',MODULE+'.ragged_window_probe','run',str(n)],fit=True,
            seconds=600,threads=4,memory=4 if n==1000000 else 6,disk=.5 if n==1000000 else 1.5,
            outputs=[out],dependencies=[MASTER,rp,QUAL],priority=54)
        validate(read(ROOT/'specs'/(identifier+'.job.json')),read(ROOT/'campaign.json'))
    print('R20 registered at1M and4M before either new source outcome.')


def run(n):
    validate_core();start=time.monotonic();rp,out=paths(n);reg=read(rp);n=int(n)
    assert reg['source']==bind(Path(__file__)) and reg['qualification']==bind(QUAL)
    assert reg['master']==bind(MASTER)
    for b in reg['source_dependencies']:assert bind(b['path'])==b
    for b in [reg['parent'],reg['graph']]:assert bind(b['path'])==b
    fit=read(reg['parent']['path']);assert fit['reference_count']==fit['fitted_rows']==n
    assert not fit['query_interactions'] and fit['query_rows_in_affinities']==fit['query_rows_in_repulsion']==0
    for key in ['coordinates','partition']:assert bind(fit[key]['path'])==fit[key]
    g=read(reg['graph']['path']);assert g['partition']==fit['partition']
    work=Path(reg['work']);work.mkdir(parents=True,exist_ok=True);cp=work/'contract.json'
    immutable(cp,dict(registration=bind(rp),qualification=bind(QUAL),source=bind(Path(__file__))))
    tasks=[]
    for family in ['ragged_metis2','ragged_pagerank3']:
        folder=work/family;folder.mkdir(exist_ok=True)
        tasks.extend((family,(b,fit['coordinates'],fit['partition']['path'],str(rp),str(folder),bind(cp))) for b in g['files'])
    new={'ragged_metis2':[],'ragged_pagerank3':[]}
    with mp.get_context('spawn').Pool(reg['workers']) as pool:
        for family,record in pool.imap_unordered(worker,tasks,chunksize=1):
            new[family].append(record);done=sum(map(len,new.values()))
            if done%32==0:
                write(work/'progress.json',dict(completed=done,total=len(tasks),elapsed_seconds=time.monotonic()-start,updated_utc=now()))
                print('RAGGED SOURCE',n,done,len(tasks),round(time.monotonic()-start,2),flush=True)
    for records in new.values():
        records.sort(key=lambda r:r['parent']);assert [r['parent'] for r in records]==list(range(512))
        assert sum(r['population'] for r in records)==n
    new['ragged_pagerank2']=[dict(r,options=core.capped_options(r['nodes'],2),
        tree_cut_depth_cap=2,unused_deeper_nodes_retained_for_shared_artifact=True) for r in new['ragged_pagerank3']]
    statistics={};families={}
    for family,b in reg['existing_statistics'].items():
        assert bind(b['path'])==b;d=read(b['path']);assert d['parent_fit']==reg['parent']
        families[family]=d['records'];statistics[family]=b
    for family,records in new.items():
        sp=work/family/'complete.json'
        immutable(sp,dict(status='complete',parent_fit=reg['parent'],records=records,contract=bind(cp),
            reference_only_proposals_and_selection=True,query_coordinates_read_by_proposals=False,
            query_rows_in_partition_fit=0,qualification=bind(QUAL),source=bind(Path(__file__)),completed_utc=now()))
        statistics[family]=bind(sp)
    witnesses=root_replay(dict(families,**new))
    collections=dict(control=combine(families),
        ragged2=combine(dict(families,ragged_metis2=new['ragged_metis2'],ragged_pagerank2=new['ragged_pagerank2'])),
        ragged3=combine(dict(families,ragged_metis2=new['ragged_metis2'],ragged_pagerank2=new['ragged_pagerank2'],ragged_pagerank3=new['ragged_pagerank3'])))
    original=sum(r['population']**2 for r in families['metis'])/n;results=[];controls=[]
    old=read(ROOT/'reports/round17-diffusion-window-probe-v1.json') if n==1000000 else None
    for arm,budget in reg['arms'].items():
        decisions={k:allocate(value,n,budget,reg['loss_quantum']) for k,value in collections.items()}
        assert decisions['ragged3']['loading_reduction']>=decisions['ragged2']['loading_reduction']>=decisions['control']['loading_reduction']
        if old:
            expected=next(r for r in old['records'] if r['mode']=='extended' and r['arm']==arm)
            assert decisions['control']==expected['portfolio']
        for mode,baseline in [('control','control'),('ragged2','control'),('ragged3','ragged2')]:
            decision=decisions[mode];base=decisions[baseline]
            loading=original-decision['loading_reduction'];baseline_loading=original-base['loading_reduction']
            selected=[]
            for record,choice in zip(collections[mode],decision['choices']):
                option=record['options'][choice]
                selected.append(dict(parent=record['parent'],family=option['family'],original_option=option['original_option']))
            gain=1-loading/baseline_loading
            row=dict(mode=mode,arm=arm,budget=budget,portfolio=decision,baseline_mode=baseline,baseline_portfolio=base,
                selected=selected,original_reference_weighted_loading=original,
                baseline_reference_weighted_loading=baseline_loading,portfolio_reference_weighted_loading=loading,
                additional_relative_loading_reduction=gain,
                proxy_admission_passed=mode!='control' and budget>0 and gain>=reg['source_admission_minimum_relative_loading_reduction'])
            (controls if mode=='control' else results).append(row)
    immutable(out,dict(status='complete',registration=bind(rp),master=bind(MASTER),qualification=bind(QUAL),
        statistics=statistics,records=results,controls=controls,all_owner_roots_replayed_bitwise=witnesses,
        query_coordinates_read=False,query_truth_read=False,reference_count=n,source_support_rows=2000000,
        one_million_existing_four_family_control_replayed_exactly=n==1000000,
        source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R20 source outcomes',n,[(r['mode'],r['arm'],r['additional_relative_loading_reduction'],r['proxy_admission_passed']) for r in results],flush=True)


if __name__=='__main__':{'stage':stage,'run':run}[sys.argv[1]](*sys.argv[2:])
