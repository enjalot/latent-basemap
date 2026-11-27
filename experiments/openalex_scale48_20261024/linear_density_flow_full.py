"""R32 full-owner replication with unchanged paired transport and source gates."""
from .common import *
from . import linear_density_flow_probe as probe
from . import density_transport_full as heat_full
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
import multiprocessing as mp
import numpy as np
import copy
import time
import sys

MASTER=ROOT/'registrations/round32-linear-density-flow-full-v1.json'
QUAL=ROOT/'reports/linear-density-flow-full-qualification-v1.json'
BASE=ROOT/'data/linear-density-flow-full'
OUT=ROOT/'reports/round32-linear-density-flow-full-source-v1.json'
ASSEMBLED=BASE/'assembled.json'
ARMS=['linear_radius','linear_uniform']
NAMES={a:'support2m-reference1m-direct512-'+a for a in ARMS}


def validate():
    probe.validate();heat_full.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for key in ['probe_source','probe_result','probe_registration','heat_source_registration']:
        assert bind(q[key]['path'])==q[key]
    assert read(probe.OUT)['full_owner_replication_admitted']
    if MASTER.exists():
        r=read(MASTER);assert r['source']==bind(Path(__file__)) and r['qualification']==bind(QUAL)
        assert r['intent']==bind(probe.INTENT) and r['owners']==q['owners']


def worker(owner):return injected(probe.worker,MASTER=MASTER,BASE=BASE)(owner)


def fit():
    validate();start=time.monotonic()
    with mp.get_context('spawn').Pool(4) as pool:records=pool.map(worker,range(512),chunksize=1)
    immutable(BASE/'fits.json',dict(status='complete',registration=bind(MASTER),owners=records,
        source=bind(Path(__file__)),original_worker=bind(probe.__file__),elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def summarize():
    validate();injected(probe.summarize,validate=validate,MASTER=MASTER,BASE=BASE,OUT=OUT)()


def assemble():
    validate();start=time.monotonic();reg=read(MASTER);source=read(OUT)
    assert source['registration']==bind(MASTER)
    if not source['full_owner_replication_admitted']:
        immutable(ASSEMBLED,dict(status='complete',registration=bind(MASTER),source_readout=bind(OUT),
            independent_query_evaluation_admitted=False,fits={},reason='Unchanged full-owner source/cost gate failed.',completed_utc=now()))
        return
    parent=read(reg['parent_fit']['path']);p=read(reg['partition']['path']);n=1000000
    owner=np.load(p['owner']['path'],mmap_mode='r')[:n];seen=np.zeros(n,bool)
    world={a:np.empty((n,2),np.float64) for a in ARMS};worker_seconds=0.;fitted=read(BASE/'fits.json')
    assert len(fitted['owners'])==512
    for binding in fitted['owners']:
        assert bind(binding['path'])==binding;f=read(binding['path']);i=read(f['input']['path'])
        for b in [f['arrays'],i['arrays']]:assert bind(b['path'])==b
        with np.load(i['arrays']['path']) as a:rows=a['rows']
        assert not seen[rows].any() and np.all(owner[rows]==f['owner']);seen[rows]=True
        with np.load(f['arrays']['path']) as a:
            np.testing.assert_array_equal(a['rows'],rows)
            for arm in ARMS:world[arm][rows]=a[arm]
        worker_seconds+=f['elapsed_seconds']
    assert seen.all();geo=Rectangles(p);native=np.load(parent['coordinates']['path'],mmap_mode='r');fits={}
    for arm in ARMS:
        value=world[arm];audit=geo.audit(native,value)
        assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
        np.testing.assert_array_equal(geo.route(value)[0][:,1],owner)
        name=NAMES[arm];folder=ROOT/'fits'/name;folder.mkdir();path=folder/'coordinates.f64.npy';np.save(path,value)
        record=copy.deepcopy(parent)
        record.update(name=name,arm=arm,coordinates=bind(path),local=bind(path),
            transforms=[dict(owner=k,scale=1.,local_center=[0.,0.],world_center=[0.,0.]) for k in range(512)],
            local_coordinate_semantics='World coordinates with identity affine transforms; no repacking.',
            reference_postprocess='Linear density equalization inside the unchanged native owners.',
            mode='Reference-only fixed-target transport; independent query rows remain unfitted.',
            registration=bind(MASTER),master=bind(MASTER),qualification=bind(QUAL),
            source_graph=reg['graph'],native_reference_fit=reg['parent_fit'],containment=audit,
            additional_tsne_updates=0,inherited_tsne_updates=parent['tsne_updates'],isotropic_repacking_performed=False,
            query_methods=heat_full.METHODS,query_interactions=False,all_evaluated_queries_fitted=False,
            query_rows_in_affinities=0,query_rows_in_repulsion=0,
            worker_seconds=worker_seconds,worker_seconds_scope='Shared four-arm source screen,three timing repeats; source readout included. Not the incremental production transport cost; those timers are separate.',
            elapsed_seconds=time.monotonic()-start,elapsed_scope='Assembly only; inherited targets and paired transport have separate receipts.',
            source=bind(Path(__file__)),completed_utc=now())
        fp=folder/'fit.json';immutable(fp,record);fits[arm]=bind(fp)
    immutable(ASSEMBLED,dict(status='complete',registration=bind(MASTER),source_readout=bind(OUT),
        independent_query_evaluation_admitted=True,fits=fits,source=bind(Path(__file__)),
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R32 two full-owner maps assembled; independent-query evaluator still requires qualification.',flush=True)


def qualify():
    probe.validate();heat_full.validate();screen=read(probe.OUT)
    assert screen['full_owner_replication_admitted'] and all(screen['source_gate_components'].values())
    heat=read(heat_full.MASTER);prepared=read(heat_full.BASE/'prepared.json');fits=read(heat_full.BASE/'fits.json')
    assert heat['parent_fit']==read(probe.INTENT)['initial_scope']['parent_fit']
    assert prepared['registration']==fits['registration']==bind(heat_full.MASTER)
    owners=[];seen=np.zeros(1000000,bool)
    for ib,fb in zip(prepared['inputs'],fits['owners']):
        i,f=read(ib['path']),read(fb['path']);assert f['input']==ib and i['owner']==f['owner']
        for b in [ib,fb,i['arrays'],f['arrays']]:assert bind(b['path'])==b
        assert i['registration']==f['registration']==bind(heat_full.MASTER)
        with np.load(i['arrays']['path']) as a:
            rows=a['rows'];assert (rows<1000000).all() and not seen[rows].any();seen[rows]=True
            assert len(rows)==i['population']
        owners.append(dict(owner=i['owner'],population=i['population'],input=ib,original_fit=fb))
    assert seen.all() and [o['owner'] for o in owners]==list(range(512))
    assert injected(probe.worker,MASTER=MASTER,BASE=BASE).__code__ is probe.worker.__code__
    assert injected(probe.summarize,MASTER=MASTER,BASE=BASE,OUT=OUT).__code__ is probe.summarize.__code__
    for name in NAMES.values():assert not (ROOT/'fits'/name/'fit.json').exists()
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),probe_source=bind(probe.__file__),
        probe_result=bind(probe.OUT),probe_registration=bind(probe.MASTER),heat_source_registration=bind(heat_full.MASTER),
        owners=owners,all_reference_rows_exactly_once=True,worker_and_summary_code_objects_unchanged=True,
        all_fields_targets_repetitions_and_gates_unchanged=True,query_rows_excluded_from_prepared_inputs=True,
        assembly_policy='Exact owner scatter into the original reference order, unchanged partition and query anchors,identity world-coordinate local transforms,all-owner half-open containment replay.',
        no_new_full_flow_or_query_outcome_opened=True,completed_utc=now()))
    print('R32 full source replication qualified: all512 owners and1M reference rows.',flush=True)


def stage():
    validate();q=read(QUAL);intent=read(probe.INTENT);heat=read(heat_full.MASTER)
    immutable(MASTER,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),
        intent=bind(probe.INTENT),probe_admission=bind(probe.OUT),owners=q['owners'],names=NAMES,
        parent_fit=heat['parent_fit'],partition=heat['partition'],graph=heat['graph'],
        source_support_rows=2000000,reference_count=1000000,reference_role='ref_heldout',
        source_screen_gate=intent['source_screen_gate'],prospective_full_query_gate=intent['prospective_full_query_gate'],
        prospective_scale_policy=intent['prospective_scale_policy'],query_evaluation_registered=False,registered_utc=now()))
    for action,seconds,threads,memory,fit_flag,out,deps in [
        ('fit',600,4,6,True,BASE/'fits.json',[MASTER,QUAL]),
        ('summarize',180,2,6,False,OUT,[BASE/'fits.json']),
        ('assemble',180,2,6,False,ASSEMBLED,[OUT])]:
        identifier='r32-linear-density-full-'+action
        job(identifier,[PYTHON,'-m',MODULE+'.linear_density_flow_full',action],seconds=seconds,threads=threads,
            memory=memory,fit=fit_flag,disk=.2,outputs=[out],dependencies=deps,priority=38 if fit_flag else 35)
        validate_job(read(ROOT/'specs'/(identifier+'.job.json')),read(ROOT/'campaign.json'))
    print('R32 full source replication queued; no query or4M jobs installed.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
