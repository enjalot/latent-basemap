"""Conditional R29 transfer of unchanged diffusion to matched support/reference cells."""
from .common import *
from . import density_transport_full as full
from . import density_transport_probe as probe
from . import density_transport_evaluation as initial
from . import support_reference_transfer as matched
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

MASTER=ROOT/'registrations/round29-density-transport-scaling-v1.json'
QUAL=ROOT/'reports/density-transport-scaling-qualification-v1.json'
BASE=ROOT/'data/density-transport-scaling'
REPORTS=ROOT/'reports/density-transport-scaling'
ADMISSION=initial.BASE/'transfer-admitted.json'
CASES=[(4,1000000),(2,4000000),(4,4000000)]
ARMS=full.ARMS


def case(support,count):
    c=matched.paths(support,count);key=f'support{c["support"]}m-ref{c["n"]//1000000}m'
    folder=BASE/key
    return dict(c,count=c['n'],key=key,folder=folder,registration=folder/'registration.json',
        source_report=REPORTS/(key+'-source.json'),
        names={a:c['tag']+'-density-'+a for a in ARMS})


def prepare_adapter(registration,folder):
    tree=ast.parse(inspect.getsource(probe.prepare_worker));changes=[0,0]
    class BindPopulation(ast.NodeTransformer):
        def visit_Constant(self,node):
            if node.value==1000000:changes[0]+=1;return ast.parse("r['reference_count']",mode='eval').body
            if node.value=='ref_heldout':changes[1]+=1;return ast.parse("r['reference_role']",mode='eval').body
            return node
    tree=BindPopulation().visit(tree);assert changes==[1,1]
    namespace=dict(probe.__dict__,MASTER=registration,BASE=folder,__file__=__file__)
    exec(compile(ast.fix_missing_locations(tree),__file__,'exec'),namespace)
    return namespace['prepare_worker'],changes


def assemble_adapter(c):
    tree=ast.parse(inspect.getsource(full.assemble));changes=[0,0]
    class BindPopulation(ast.NodeTransformer):
        def visit_Constant(self,node):
            if node.value==1000000:changes[0]+=1;return ast.parse("reg['reference_count']",mode='eval').body
            if node.value==2000000:changes[1]+=1;return ast.parse("reg['source_support_rows']",mode='eval').body
            return node
    tree=BindPopulation().visit(tree);assert changes==[10,1]
    namespace=dict(full.__dict__,MASTER=c['registration'],BASE=c['folder'],OUT=c['source_report'],
        validate=lambda:validate(c['support'],c['count']),__file__=__file__)
    exec(compile(ast.fix_missing_locations(tree),__file__,'exec'),namespace)
    return namespace['assemble'],changes


def validate(support=None,count=None):
    initial.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for b in q['bound_sources']:assert bind(b['path'])==b
    r=read(MASTER);assert r['source']==bind(Path(__file__)) and r['qualification']==bind(QUAL)
    assert r['initial_admission']==bind(ADMISSION) and read(ADMISSION)['transfer_admitted']
    if support is not None:
        c=case(support,count);r=read(c['registration'])
        assert (c['support'],c['count']) in CASES and r['master']==bind(MASTER)
        for key in ['parent_fit','partition','graph']:assert bind(r[key]['path'])==r[key]
        assert r['reference_count']==c['count'] and r['source_support_rows']==c['support']*1000000
        assert r['reference_role']==c['role'] and r['names']==c['names']


def prepare_worker(args):
    support,count,owner=args;c=case(support,count)
    return prepare_adapter(c['registration'],c['folder'])[0](owner)


def fit_worker(args):
    support,count,owner=args;c=case(support,count);original=full.adapted_fit()[0]
    function=injected(original,MASTER=c['registration'],BASE=c['folder'],__file__=__file__)
    assert function.__code__ is original.__code__;return function(owner)


def prepare(support,count):
    c=case(support,count);validate(c['support'],c['count']);t=time.monotonic();p=read(c['partition'])
    source=probe.Source('openalex-denseon')
    np.testing.assert_array_equal(np.load(p['ids']['path'],mmap_mode='r')[:c['count']],
        source.arrays(c['role'])[1][:c['count']]);source.close()
    with mp.get_context('spawn').Pool(4) as pool:
        inputs=pool.map(prepare_worker,[(c['support'],c['count'],k) for k in range(512)],chunksize=1)
    details=[read(b['path']) for b in inputs]
    assert sum(d['population'] for d in details)==c['count'] and [d['owner'] for d in details]==list(range(512))
    immutable(c['folder']/'prepared.json',dict(status='complete',registration=bind(c['registration']),inputs=inputs,
        ordered_reference_ids_replayed=True,queries_excluded_from_all_targets=True,
        native_source_recall_scope='Recomputed on the unchanged native world map and the bound same-owner source15 graph.',
        elapsed_seconds=time.monotonic()-t,source=bind(Path(__file__)),completed_utc=now()))
    print('R29 scaling targets prepared',c['key'],flush=True)


def fit(support,count):
    c=case(support,count);validate(c['support'],c['count']);t=time.monotonic()
    with mp.get_context('spawn').Pool(4) as pool:
        records=pool.map(fit_worker,[(c['support'],c['count'],k) for k in range(512)],chunksize=1)
    immutable(c['folder']/'fits.json',dict(status='complete',registration=bind(c['registration']),owners=records,
        elapsed_seconds=time.monotonic()-t,source=bind(Path(__file__)),completed_utc=now()))
    print('R29 scaling diffusion pair complete',c['key'],flush=True)


def assemble(support,count):
    c=case(support,count);validate(c['support'],c['count']);assemble_adapter(c)[0]()


def qualify():
    initial.validate();rng=np.random.default_rng(2026102515);fixtures=[]
    with tempfile.TemporaryDirectory(dir=ROOT/'data') as tmp:
        root=Path(tmp)
        for n,role in [(128,'ref_heldout'),(192,'proj_8m')]:
            folder=root/str(n);folder.mkdir();world=rng.uniform(.05,.95,(n,2));vectors=rng.normal(size=(n,12)).astype(np.float32)
            vectors/=np.linalg.norm(vectors,axis=1,keepdims=True);rows=rng.permutation(n+4).astype(np.int32)
            ref=np.flatnonzero(rows<n);queries=np.flatnonzero(rows>=n);indices=np.empty((n+4,32),np.int32)
            for index in range(n+4):
                candidates=ref[ref!=index];indices[index]=np.r_[index,candidates[:31]]
            graph=folder/'graph.npz';np.savez(graph,rows=rows,indices=indices)
            arrays={}
            for key,value in [('owner',np.zeros(n+4,np.int32)),('coordinates',world),
                              ('lower',np.zeros((1,2))),('upper',np.ones((1,2)))]:
                p=folder/(key+'.npy');np.save(p,value);arrays[key]=bind(p)
            pp=folder/'partition.json';write(pp,{k:arrays[k] for k in ['owner','lower','upper']})
            fp=folder/'fit.json';write(fp,dict(coordinates=arrays['coordinates']))
            gp=folder/'graph.json';write(gp,dict(files=[bind(graph)]))
            rp=folder/'registration.json';write(rp,dict(parent_fit=bind(fp),partition=bind(pp),graph=bind(gp),
                reference_count=n,reference_role=role))
            reads=[]
            class FixtureSource:
                def __init__(self,dataset):assert dataset=='openalex-denseon'
                def vectors(self,input_role,positions,normalize):
                    assert normalize and (positions<n).all();reads.append((input_role,positions.copy()))
                    return vectors[positions]
                def close(self):pass
            old=injected(probe.prepare_worker,MASTER=rp,BASE=folder/'old',Source=FixtureSource,
                reference_prefix=lambda r,i,ignored:probe.reference_prefix(r,i,n))
            new=prepare_adapter(rp,folder/'new')[0];new=injected(new,Source=FixtureSource)
            old_record=read(old(0)['path']);new_record=read(new(0)['path'])
            assert reads[0][0]=='ref_heldout' and reads[1][0]==role
            np.testing.assert_array_equal(reads[0][1],reads[1][1]);assert len(reads[1][1])==n
            with np.load(old_record['arrays']['path']) as a,np.load(new_record['arrays']['path']) as b:
                assert a.files==b.files
                for key in a.files:np.testing.assert_array_equal(a[key],b[key])
            for key in ['population','source_radius_median','map_radius_median','native_source_recall_sum']:
                assert old_record[key]==new_record[key]
            fixtures.append(dict(reference_rows=n,query_rows=4,role=role,
                prepared_arrays_bitwise_replay=True,correct_role_and_reference_only_rows=True,interleaved_query_rows_excluded=True))
    source=probe.Source('openalex-denseon');parents=[]
    for support,count in CASES:
        c=case(support,count);fp=ROOT/'fits'/c['cold']/'fit.json';f=read(fp);p=read(c['partition']);g=read(c['graph'])
        assert f['partition']==bind(c['partition']) and f['reference_count']==f['fitted_rows']==count
        assert not f['query_interactions'] and f['dimension']==2 and p['reference_role']==c['role']
        assert g['partition']==bind(c['partition']) and len(g['files'])==512
        teacher=read(p['original_teacher']['path']);assert teacher['training_rows']==support*1000000
        np.testing.assert_array_equal(np.load(p['ids']['path'],mmap_mode='r')[:count],source.arrays(c['role'])[1][:count])
        assert not c['source_report'].exists() and all(not (ROOT/'fits'/name/'fit.json').exists() for name in c['names'].values())
        _,changes=assemble_adapter(c);assert changes==[10,1]
        parents.append(dict(support_rows=support*1000000,reference_rows=count,role=c['role'],native_fit=bind(fp),
            partition=bind(c['partition']),graph=bind(c['graph']),teacher=p['original_teacher']))
    source.close()
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),
        bound_sources=[bind(m.__file__) for m in [full,probe,initial,matched]],
        preparation_literal_substitutions=[1,1],assembly_literal_substitutions=[10,1],fixtures=fixtures,parents=parents,
        diffusion_fit_code_object_unchanged=True,all_transport_parameters_and_source_gates_unchanged=True,
        no_new_production_fit_or_query_outcome_opened=True,completed_utc=now()))
    print('R29 scaling adapter qualified: two prefix/role replays and all three parent identities.',flush=True)


def stage():
    initial.validate();q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    decision=read(ADMISSION);assert decision['transfer_admitted'] and decision['registration']==bind(initial.REG)
    from . import density_transport_scaling_evaluation as evaluation
    eq=read(evaluation.QUAL);assert eq['status']=='passed' and eq['source']==bind(evaluation.__file__)
    immutable(MASTER,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),
        initial_admission=bind(ADMISSION),initial_full_registration=bind(full.MASTER),initial_evaluation=bind(initial.REG),
        evaluation_source=bind(evaluation.__file__),evaluation_qualification=bind(evaluation.QUAL),
        cases=q['parents'],arms=ARMS,query_methods=full.METHODS,
        parameters='Unchanged source/constant-radius targets, strength .25, 48x48 grid, sigma1.5, no-flux transport and original native owner bounds.',
        scope='All three remaining matched 2M/4M support by heldout1M/projection4M reference cells, both arms, all metrics. Initial passing case is reused. No8M.',
        continuation='Every transferred cell receives independent queries regardless of its descriptive source gate; no successful-scale-only filtering.',
        protected_roles_opened=False,registered_utc=now()))
    prior=read(full.MASTER)
    for support,count in CASES:
        c=case(support,count);fp=ROOT/'fits'/c['cold']/'fit.json'
        immutable(c['registration'],dict(status='registered',master=bind(MASTER),qualification=bind(QUAL),
            parent_fit=bind(fp),partition=bind(c['partition']),graph=bind(c['graph']),names=c['names'],
            reference_count=count,reference_role=c['role'],source_support_rows=support*1000000,
            source_screen_gate=prior['source_screen_gate'],arms=prior['arms'],query_methods=full.METHODS,
            source=bind(Path(__file__)),registered_utc=now()))
        for action,seconds,threads,memory,isfit,out,deps in [
            ('prepare',600,4,8,False,c['folder']/'prepared.json',[c['registration'],QUAL]),
            ('fit',600,4,6,True,c['folder']/'fits.json',[c['registration'],QUAL,c['folder']/'prepared.json']),
            ('assemble',300,2,6,False,c['source_report'],[c['registration'],QUAL,c['folder']/'fits.json'])]:
            ident='r29-scale-'+c['key']+'-'+action
            job(ident,[PYTHON,'-m',MODULE+'.density_transport_scaling',action,support,count],seconds=seconds,
                threads=threads,memory=memory,fit=isfit,disk=.6 if count==4000000 else .2,
                outputs=[out],dependencies=deps,priority=38)
            validate_job(read(ROOT/'specs'/(ident+'.job.json')),read(ROOT/'campaign.json'))
        job('r29-scale-'+c['key']+'-evaluation',[PYTHON,'-m',MODULE+'.density_transport_scaling_evaluation','stage',support,count],
            seconds=120,threads=2,memory=4,disk=.03,outputs=[evaluation.staged(support,count)],
            dependencies=[c['source_report'],evaluation.QUAL,MASTER],priority=35)
    print('R29 matched density transfer admitted and queued for all three remaining cells.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
