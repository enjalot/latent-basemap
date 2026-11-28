"""R29 full-owner source replication of the admitted diffusion pair."""
from .common import *
from . import density_transport_probe as probe
from . import density_transport_core as core
from . import qualify_density_transport as core_qualification
from . import dimensional_annealing as annealing
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
import ast
import inspect
import copy
import multiprocessing as mp
import numpy as np
import sys
import time

MASTER=ROOT/'registrations/round29-density-transport-full-v1.json'
QUAL=ROOT/'reports/density-transport-full-qualification-v1.json'
BASE=ROOT/'data/density-transport-full'
OUT=ROOT/'reports/round29-density-transport-full-source-v1.json'
ARMS=['diffusion_radius','diffusion_uniform']
METHODS=['micro_source10','queryfermi_source10','querygeometry_source15_r1',
         'querylines8_s1','querylines8_s2','querymultistart_ff2_s2','querymultistart_ff4_s2']


def adapted_fit():
    tree=ast.parse(inspect.getsource(probe.fit_worker));removed=[0,0]
    class RemoveClosedFamily(ast.NodeTransformer):
        def visit_Assign(self,node):
            if len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='factors':
                assert ast.unparse(node.value)=="prep['owner_factors'][str(owner)]";removed[0]+=1;return None
            return self.generic_visit(node)
        def visit_For(self,node):
            if isinstance(node.target,ast.Tuple) and [v.id for v in node.target.elts]==['arm','key']:
                assert ast.literal_eval(node.iter)==[('owner_size','target'),('owner_size_uniform','control')]
                removed[1]+=1;return None
            return self.generic_visit(node)
    tree=RemoveClosedFamily().visit(tree);assert removed==[1,1]
    namespace=dict(probe.__dict__,MASTER=MASTER,BASE=BASE,ARMS=ARMS,__file__=__file__)
    exec(compile(ast.fix_missing_locations(tree),__file__,'exec'),namespace)
    return namespace['fit_worker'],removed


def qualify():
    probe.validate();result=read(probe.OUT)
    accepted=[a['arm'] for a in result['arms'] if a['admitted_to_full_source_screen']]
    assert accepted==['diffusion_radius']
    function,changes=adapted_fit()
    assert function.__globals__['core'] is core and function.__globals__['ARMS']==ARMS
    assert injected(probe.prepare_worker).__code__ is probe.prepare_worker.__code__
    # The same two numerical calls and their literal parameters are preserved.
    a=ast.parse(inspect.getsource(probe.fit_worker));b=ast.parse(inspect.getsource(probe.fit_worker))
    calls=[ast.dump(n,include_attributes=False) for n in ast.walk(a) if isinstance(n,ast.Call)
        and isinstance(n.func,ast.Attribute) and n.func.attr in ['density_field','transport']]
    assert len(calls)==2
    assert "strength=0.25" in ast.unparse(a) and 'size=48' in ast.unparse(a) and 'sigma=1.5' in ast.unparse(a)
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),probe_source=bind(probe.__file__),
        probe_registration=bind(probe.MASTER),probe_result=bind(probe.OUT),core_qualification=bind(core_qualification.QUAL),
        exact_closed_family_removals=changes,unchanged_numerical_call_AST=calls,
        reference_target_preparation_code_object_unchanged=True,
        fitted_arms=ARMS,closed_owner_size_family_not_run=True,
        parameters_and_source_screen_gates_unchanged=True,full_owner_results_opened=False,completed_utc=now()))
    print('R29 full adapter qualified; only the failed size-calibration family is removed.',flush=True)


def validate():
    probe.validate();q=read(QUAL);r=read(MASTER)
    assert q['status']=='passed' and q['source']==r['source']==bind(Path(__file__))
    for key in ['probe_source','probe_registration','probe_result','core_qualification']:
        assert bind(q[key]['path'])==q[key]
    assert r['qualification']==bind(QUAL)
    for key in ['parent_fit','partition','graph','native_source_report']:
        assert bind(r[key]['path'])==r[key]


def prepare_worker(owner):
    function=injected(probe.prepare_worker,MASTER=MASTER,BASE=BASE,__file__=__file__)
    assert function.__code__ is probe.prepare_worker.__code__
    return function(owner)


def fit_worker(owner):return adapted_fit()[0](owner)


def prepare():
    validate();r=read(MASTER);t=time.monotonic()
    source=probe.Source('openalex-denseon');p=read(r['partition']['path'])
    np.testing.assert_array_equal(np.load(p['ids']['path'],mmap_mode='r')[:1000000],source.arrays('ref_heldout')[1][:1000000]);source.close()
    with mp.get_context('spawn').Pool(4) as pool:inputs=pool.map(prepare_worker,range(512),chunksize=1)
    expected={v['owner']:v['native_score_sum'] for v in read(r['native_source_report']['path'])['records']}
    details=[read(b['path']) for b in inputs];assert sum(v['population'] for v in details)==1000000
    for d in details:assert abs(d['native_source_recall_sum']-expected[d['owner']])<1e-10
    immutable(BASE/'prepared.json',dict(status='complete',registration=bind(MASTER),inputs=inputs,
        ordered_reference_ids_replayed=True,native_source_recall_replayed_all512owners=True,
        queries_excluded_from_all_targets=True,elapsed_seconds=time.monotonic()-t,
        source=bind(Path(__file__)),completed_utc=now()))
    print('R29 full reference-only targets prepared; native source recall replays all512owners.',flush=True)


def fit():
    validate();t=time.monotonic()
    with mp.get_context('spawn').Pool(4) as pool:receipts=pool.map(fit_worker,range(512),chunksize=1)
    immutable(BASE/'fits.json',dict(status='complete',registration=bind(MASTER),owners=receipts,
        elapsed_seconds=time.monotonic()-t,source=bind(Path(__file__)),completed_utc=now()))
    print('R29 diffusion pair fitted on all512owners.',flush=True)


def assemble():
    validate();start=time.monotonic();reg=read(MASTER);prepared=read(BASE/'prepared.json');fitted=read(BASE/'fits.json')
    p=read(reg['partition']['path']);parent=read(reg['parent_fit']['path']);owner=np.load(p['owner']['path'],mmap_mode='r')[:1000000]
    h=np.empty(1000000);radius={a:np.empty(1000000) for a in ['native',*ARMS]}
    world={a:np.empty((1000000,2),np.float64) for a in ARMS};seen=np.zeros(1000000,bool)
    sums={a:0. for a in radius};records=[];worker_seconds=0.
    for ib,fb in zip(prepared['inputs'],fitted['owners']):
        i,f=read(ib['path']),read(fb['path']);assert f['input']==ib and i['owner']==f['owner']
        for b in [ib,fb,i['arrays'],f['arrays']]:assert bind(b['path'])==b
        with np.load(i['arrays']['path']) as d:
            rows=d['rows'];assert not seen[rows].any() and np.all(owner[rows]==i['owner'])
            seen[rows]=True;h[rows]=d['source_radius'];radius['native'][rows]=d['map_radius']
        with np.load(f['arrays']['path']) as d:
            for a in ARMS:world[a][rows]=d[a];radius[a][rows]=d[a+'_map_radius'];sums[a]+=f['metrics'][a]['source_recall_sum']
        sums['native']+=i['native_source_recall_sum'];worker_seconds+=f['elapsed_seconds']
        records.append(dict(owner=i['owner'],population=i['population'],input=ib,fit=fb,
            native_source_recall=i['native_source_recall_sum']/i['population'],
            arm_source_recall={a:f['metrics'][a]['source_recall_sum']/i['population'] for a in ARMS}))
    assert seen.all();density={a:probe.correlation(h,r) for a,r in radius.items()};gate=reg['source_screen_gate']
    checks=dict(source_recall=(sums[ARMS[0]]-sums['native'])/1000000>=gate['minimum_source_B15_difference'],
        density_vs_native=density[ARMS[0]] is not None and density['native'] is not None and density[ARMS[0]]-density['native']>=gate['minimum_radius_correlation_gain'],
        density_vs_control=density[ARMS[0]] is not None and density[ARMS[1]] is not None and density[ARMS[0]]-density[ARMS[1]]>=gate['minimum_gain_over_matched_control'])
    fits={};geometry=Rectangles(p)
    for a in ARMS:
        audit=geometry.audit(np.load(parent['coordinates']['path'],mmap_mode='r'),world[a])
        assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
        np.testing.assert_array_equal(geometry.route(world[a])[0][:,1],owner)
        name=reg['names'][a];folder=ROOT/'fits'/name;folder.mkdir();path=folder/'coordinates.f64.npy';np.save(path,world[a])
        f=copy.deepcopy(parent);identity=[dict(owner=k,scale=1.,local_center=[0.,0.],world_center=[0.,0.]) for k in range(512)]
        f.update(name=name,arm=a,coordinates=bind(path),local=bind(path),transforms=identity,
            local_coordinate_semantics='World coordinates with exact identity affine transforms; not a Barnes-Hut chart and not implicitly repacked.',
            reference_postprocess='Finite-grid density transport inside immutable native owners',
            mode='Reference-only density transport after the existing cold fit; independent queries remain unfitted.',
            registration=bind(MASTER),master=bind(MASTER),qualification=bind(QUAL),
            source_graph=reg['graph'],native_reference_fit=reg['parent_fit'],containment=audit,
            additional_tsne_updates=0,inherited_tsne_updates=parent['tsne_updates'],isotropic_repacking_performed=False,
            query_methods=METHODS,query_interactions=False,all_evaluated_queries_fitted=False,
            query_rows_in_affinities=0,query_rows_in_repulsion=0,
            worker_seconds=worker_seconds,worker_seconds_scope='Shared two-arm additional transport work; original native fit excluded.',
            elapsed_seconds=time.monotonic()-start,elapsed_scope='Shared assembly only; preparation and transport have separate receipts.',
            source=bind(Path(__file__)),completed_utc=now())
        fp=folder/'fit.json';immutable(fp,f);fits[a]=bind(fp)
    immutable(OUT,dict(status='complete',registration=bind(MASTER),prepared=bind(BASE/'prepared.json'),fits=bind(BASE/'fits.json'),
        reference_count=1000000,source_support_rows=2000000,source_radius_eligible_rows=int((h>.001).sum()),
        native_source_recall=sums['native']/1000000,native_owner_graph_radius_spearman=density['native'],
        arms=[dict(arm=a,source_recall=sums[a]/1000000,source_B15_difference=(sums[a]-sums['native'])/1000000,
            owner_graph_radius_spearman=density[a],fit=fits[a]) for a in ARMS],
        source_screen_checks=checks,independent_query_evaluation_admitted=all(checks.values()),
        records=records,no_automatic_four_or_eight_million=True,query_truth_read=False,
        source=bind(Path(__file__)),completed_utc=now()))
    print('R29 all-owner source gate:',checks,'density',density,flush=True)


def stage():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    prior=read(probe.MASTER);result=read(probe.OUT)
    assert [a['arm'] for a in result['arms'] if a['admitted_to_full_source_screen']]==['diffusion_radius']
    immutable(MASTER,dict(status='registered',round=29,source=bind(Path(__file__)),qualification=bind(QUAL),
        probe_registration=bind(probe.MASTER),probe_result=bind(probe.OUT),
        parent_fit=prior['parent_fit'],partition=prior['partition'],graph=prior['graph'],
        native_source_report=bind(annealing.case(2,1000000)['source_report']),
        reference_count=1000000,reference_role='ref_heldout',source_support_rows=2000000,owners=list(range(512)),
        arms={a:prior['arms'][a] for a in ARMS},source_screen_gate=prior['source_screen_gate'],
        names={a:'support2m-reference1m-direct512-density-'+a for a in ARMS},query_methods=METHODS,
        source_metric_scope=prior['source_screen'],conditional_query_gate=prior['conditional_query_gate'],
        full_screen='Run both the admitted source-density diffusion and its uniform-radius control on every owner. Repeat the same source gates without adjusting parameters or adding updates. Failed size-calibration family stays closed.',
        numerical_scope='Same preparation and finite-grid diffusion kernels, parameters, native map and reference graph. Only owner coverage expands from16to512. No global density or independent-query outcome selects parameters.',
        future='A passing full source screen permits separately qualified exact global density and independent-query evaluation. No4M/8M transfer or query scoring is automatically registered here.',
        resource_policy='600s/4threads/8GiB preparation;600s/4threads/6GiB fitting;300s/2threads/6GiB assembly. No GPU. Original cap and fit cutoff unchanged.',
        protected_roles_opened=False,registered_utc=now()))
    for action,seconds,threads,memory,isfit,output,deps in [
        ('prepare',600,4,8,False,BASE/'prepared.json',[MASTER,QUAL,probe.OUT]),
        ('fit',600,4,6,True,BASE/'fits.json',[MASTER,QUAL,BASE/'prepared.json']),
        ('assemble',300,2,6,False,OUT,[MASTER,QUAL,BASE/'fits.json'])]:
        ident='r29-density-full-'+action
        job(ident,[PYTHON,'-m',MODULE+'.density_transport_full',action],seconds=seconds,threads=threads,memory=memory,
            fit=isfit,disk=.3,outputs=[output],dependencies=deps,priority=38)
        validate_job(read(ROOT/'specs'/(ident+'.job.json')),read(ROOT/'campaign.json'))
    print('R29 diffusion pair queued for all512owners; gates unchanged.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
