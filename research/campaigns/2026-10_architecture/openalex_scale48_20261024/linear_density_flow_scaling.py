"""Conditional matched-scale replication of R32 with the same paired flow worker."""
from .common import *
from . import linear_density_flow_full as full
from . import linear_density_flow_probe as probe
from . import linear_density_flow_evaluation as initial
from . import density_transport_scaling as heat
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import ast
import inspect
import multiprocessing as mp
import numpy as np
import sys
import tempfile
import time

MASTER=ROOT/'registrations/round32-linear-density-flow-scaling-v1.json'
QUAL=ROOT/'reports/linear-density-flow-scaling-qualification-v1.json'
BASE=ROOT/'data/linear-density-flow-scaling'
REPORTS=ROOT/'reports/linear-density-flow-scaling'
ADMISSION=initial.BASE/'transfer-admitted.json'
CASES=heat.CASES
ARMS=full.ARMS


def case(support,count):
    support,count=int(support),int(count);c=heat.case(support,count)
    if (support,count)==(2,1000000):
        return dict(c,folder=full.BASE,registration=full.MASTER,source_report=full.OUT,
            assembled=full.ASSEMBLED,names=full.NAMES)
    assert (support,count) in CASES;folder=BASE/c['key']
    return dict(c,folder=folder,registration=folder/'registration.json',
        source_report=REPORTS/(c['key']+'-source.json'),assembled=folder/'assembled.json',
        names={a:c['tag']+'-density-'+a for a in ARMS})


def assemble_adapter(c):
    tree=ast.parse(inspect.getsource(full.assemble));changes=[0,0]
    class Transfer(ast.NodeTransformer):
        def visit_Constant(self,node):
            if node.value==1000000:
                changes[0]+=1;return ast.parse("reg['reference_count']",mode='eval').body
            return node
        def visit_If(self,node):
            self.generic_visit(node)
            if ast.unparse(node.test)=="not source['full_owner_replication_admitted']":
                # The frozen transfer policy retains failed cells for evaluation.
                changes[1]+=1;node.test=ast.Constant(False)
            return node
    tree=Transfer().visit(tree);assert changes==[1,1]
    def publication(path,value):
        extra=dict(linear_flow_scaling=bind(MASTER),linear_flow_scaling_qualification=bind(QUAL),
            transfer_retained_regardless_of_descriptive_source_gate=True)
        immutable(path,dict(value,**extra))
    namespace=dict(full.__dict__,MASTER=c['registration'],BASE=c['folder'],OUT=c['source_report'],
        ASSEMBLED=c['assembled'],NAMES=c['names'],QUAL=QUAL,validate=lambda:validate(c['support'],c['count']),
        immutable=publication,__file__=__file__)
    exec(compile(ast.fix_missing_locations(tree),__file__,'exec'),namespace)
    return namespace['assemble'],changes


def validate(support=None,count=None):
    initial.validate();heat.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for b in q['bindings']:assert bind(b['path'])==b
    if MASTER.exists():
        r=read(MASTER);assert r['source']==bind(Path(__file__)) and r['qualification']==bind(QUAL)
        assert r['initial_admission']==bind(ADMISSION) and read(ADMISSION)['transfer_admitted']
    if support is not None:
        c=case(support,count);r=read(c['registration'])
        assert (c['support'],c['count']) in CASES and r['master']==bind(MASTER)
        assert r['query_methods']==full.heat_full.METHODS
        assert r['owners']==next(x['owners'] for x in q['cases'] if x['key']==c['key'])
        for key in ['parent_fit','partition','graph']:assert bind(r[key]['path'])==r[key]
        assert r['reference_count']==c['count'] and r['source_support_rows']==c['support']*1000000
        assert r['reference_role']==c['role'] and r['names']==c['names']


def worker(args):
    support,count,owner=args;c=case(support,count)
    function=injected(probe.worker,MASTER=c['registration'],BASE=c['folder'])
    assert function.__code__ is probe.worker.__code__;return function(owner)


def fit(support,count):
    c=case(support,count);validate(c['support'],c['count']);start=time.monotonic()
    with mp.get_context('spawn').Pool(4) as pool:
        records=pool.map(worker,[(c['support'],c['count'],k) for k in range(512)],chunksize=1)
    immutable(c['folder']/'fits.json',dict(status='complete',registration=bind(c['registration']),owners=records,
        source=bind(Path(__file__)),original_worker=bind(probe.__file__),elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def summarize(support,count):
    c=case(support,count);validate(c['support'],c['count'])
    function=injected(probe.summarize,validate=lambda:validate(c['support'],c['count']),
        MASTER=c['registration'],BASE=c['folder'],OUT=c['source_report'])
    assert function.__code__ is probe.summarize.__code__;function()


def assemble(support,count):
    c=case(support,count);validate(c['support'],c['count']);assemble_adapter(c)[0]()


def qualify():
    initial.validate();heat.validate();bindings=[bind(m.__file__) for m in [full,probe,initial,heat]]
    bindings.extend([bind(probe.INTENT),bind(initial.REG),bind(heat.MASTER)])
    cases=[]
    for support,count in CASES:
        c=case(support,count);prior=heat.case(support,count);r=read(prior['registration'])
        prepared=read(prior['folder']/'prepared.json');fitted=read(prior['folder']/'fits.json')
        assert prepared['registration']==fitted['registration']==bind(prior['registration'])
        fp=ROOT/'fits'/c['cold']/'fit.json';f=read(fp);p=read(f['partition']['path'])
        assert r['parent_fit']==bind(fp) and r['partition']==f['partition']==bind(c['partition'])
        assert r['graph']==bind(c['graph']) and f['reference_count']==f['fitted_rows']==count
        assert f['reference_role']==c['role'] and p['source_support_rows']==support*1000000
        assert f['query_rows_in_affinities']==f['query_rows_in_repulsion']==0 and not f['query_interactions']
        owner=np.load(p['owner']['path'],mmap_mode='r');seen=np.zeros(count,bool);owners=[]
        for ib,fb in zip(prepared['inputs'],fitted['owners']):
            i,z=read(ib['path']),read(fb['path']);assert z['input']==ib
            assert i['owner']==z['owner'] and i['population']==z['population']
            for b in [ib,fb,i['arrays'],z['arrays']]:assert bind(b['path'])==b
            with np.load(i['arrays']['path']) as a:
                rows=a['rows'];assert (rows>=0).all() and (rows<count).all() and not seen[rows].any()
                assert (owner[rows]==i['owner']).all() and len(rows)==i['population'];seen[rows]=True
            owners.append(dict(owner=i['owner'],population=i['population'],input=ib,original_fit=fb))
        assert seen.all() and [o['owner'] for o in owners]==list(range(512))
        assert assemble_adapter(c)[1]==[1,1]
        cases.append(dict(key=c['key'],support_rows=support*1000000,reference_rows=count,owners=owners,
            heat_registration=bind(prior['registration']),heat_prepared=bind(prior['folder']/'prepared.json'),
            heat_fitted=bind(prior['folder']/'fits.json'),native_fit=bind(fp),partition=f['partition']))
        bindings.extend([bind(prior['registration']),bind(prior['folder']/'prepared.json'),bind(prior['folder']/'fits.json'),bind(fp)])
    # Replay exact scatter against both already-observed initial maps. Force
    # the descriptive source flag false to verify mandatory transfer retention.
    c=case(2,1000000);function=assemble_adapter(c)[0]
    from experiments.openalex_windows_20261024.scale_geometry import Rectangles
    with tempfile.TemporaryDirectory(dir=ROOT/'data',prefix='linear-flow-scatter-qualification-') as tmp:
        folder=Path(tmp);(folder/'fits').mkdir();saved=[]
        def fake_read(path):
            value=read(path)
            return dict(value,full_owner_replication_admitted=False) if Path(path)==full.OUT else value
        def save(path,value):write(path,value);saved.append(Path(path))
        adapted=injected(function,ROOT=folder,ASSEMBLED=folder/'assembled.json',QUAL=full.QUAL,validate=lambda:None,
            read=fake_read,immutable=save)
        adapted()
        for name in c['names'].values():
            original=read(ROOT/'fits'/name/'fit.json');new=read(folder/'fits'/name/'fit.json')
            np.testing.assert_array_equal(np.load(original['coordinates']['path']),np.load(new['coordinates']['path']))
            for key in ['partition','query_source15','reference_role','reference_count','fitted_rows','transforms','query_methods','containment']:
                assert new[key]==original[key]
        assert len(saved)==3 and read(folder/'assembled.json')['independent_query_evaluation_admitted']
    assert injected(probe.worker).__code__ is probe.worker.__code__
    assert injected(probe.summarize).__code__ is probe.summarize.__code__
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),bindings=bindings,cases=cases,
        assembly_ast_substitutions=dict(reference_count_literals=1,source_failure_early_return_disabled=1),
        initial_two_map_scatter_replay_bitwise=True,failed_source_flag_still_assembles_both_maps=True,
        worker_and_source_summary_code_objects_unchanged=True,all_targets_parameters_and_timing_repetitions_unchanged=True,
        all_9m_transferred_reference_rows_exactly_once_inside_original_owners=True,
        transfer_methods_present_in_registration_and_fit=True,new_transfer_numerical_outcomes_opened=False,
        scale_jobs_require_original_primary_query_gate=True,completed_utc=now()))
    print('R32 matched-scale source qualification passed: three cells, nine million rows, exact initial scatter replay.',flush=True)


def stage():
    validate();decision=read(ADMISSION)
    assert decision['transfer_admitted'] and decision['registration']==bind(initial.REG)
    from . import linear_density_flow_scaling_evaluation as evaluation
    eq=read(evaluation.QUAL);assert eq['status']=='passed' and eq['source']==bind(evaluation.__file__)
    q=read(QUAL)
    immutable(MASTER,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),
        initial_admission=bind(ADMISSION),intent=bind(probe.INTENT),initial_evaluation=bind(initial.REG),
        evaluation_source=bind(evaluation.__file__),evaluation_qualification=bind(evaluation.QUAL),
        cases=[[s,n] for s,n in CASES],arms=ARMS,query_methods=full.heat_full.METHODS,
        source_gate=read(probe.INTENT)['source_screen_gate'],query_gate=read(probe.INTENT)['prospective_full_query_gate'],
        policy='All three remaining matched cells and both targets, including failed source/query gates. Reuse exact R29 prepared fields and heat outputs. No8M; no new parameter selection.',registered_utc=now()))
    for support,count in CASES:
        c=case(support,count);prior=read(heat.case(support,count)['registration'])
        owners=next(x['owners'] for x in q['cases'] if x['key']==c['key'])
        immutable(c['registration'],dict(status='registered',master=bind(MASTER),qualification=bind(QUAL),
            source=bind(Path(__file__)),intent=bind(probe.INTENT),owners=owners,names=c['names'],
            parent_fit=prior['parent_fit'],partition=prior['partition'],graph=prior['graph'],
            source_support_rows=support*1000000,reference_count=count,reference_role=c['role'],
            query_methods=full.heat_full.METHODS,source_screen_gate=read(probe.INTENT)['source_screen_gate'],
            all_transferred_maps_retained=True,registered_utc=read(MASTER)['registered_utc']))
        for action,seconds,threads,memory,fit_flag,out,deps in [
            ('fit',600,4,8,True,c['folder']/'fits.json',[c['registration'],QUAL]),
            ('summarize',300,2,8,False,c['source_report'],[c['folder']/'fits.json']),
            ('assemble',300,2,8,False,c['assembled'],[c['source_report']])]:
            identifier='r32-scale-'+c['key']+'-'+action
            job(identifier,[PYTHON,'-m',MODULE+'.linear_density_flow_scaling',action,support,count],
                seconds=seconds,threads=threads,memory=memory,fit=fit_flag,disk=.6 if count==4000000 else .2,
                outputs=[out],dependencies=deps,priority=38 if fit_flag else 35)
            validate_job(read(ROOT/'specs'/(identifier+'.job.json')),read(ROOT/'campaign.json'))
        job('r32-scale-'+c['key']+'-evaluation',[PYTHON,'-m',MODULE+'.linear_density_flow_scaling_evaluation','stage',support,count],
            seconds=180,threads=2,memory=4,disk=.03,outputs=[evaluation.staged(support,count)],
            dependencies=[c['assembled'],evaluation.QUAL,MASTER],priority=35)
    print('R32 matched-scale flow admitted after the original primary gate; all three cells retained.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
