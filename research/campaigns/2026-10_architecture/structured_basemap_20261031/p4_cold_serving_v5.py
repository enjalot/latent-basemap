"""Uninstalled exact subordinate fresh-process P4 serving cost worker.

No independent admission. One waiting admitted parent owns this child's full
process-tree lifetime, source inventory, single CPU affinity and GPU lease.
The parent supplies disposable pilot inference weights and expected hashes.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import signal
import time

from .durable_common import ROOT,MODULE,bind,checked,read,immutable,sync_directory
from .architecture_qualification_runner_v3 import process,check_sources,THREAD_KEYS

ENTRYPOINT=MODULE+'.p4_cold_serving_v5'
PARENT_ENTRYPOINT=MODULE+'.p4_complete_cost_runner_v5'


def authorize(ticket_path,ticket_sha):
    if not sys.dont_write_bytecode or sys.flags.optimize:raise RuntimeError('Ordinary python-B required')
    ticket_path=Path(ticket_path)
    ticket=read(checked(dict(path=str(ticket_path),sha256=ticket_sha)))
    ident=os.environ.get('STRUCTURED_JOB_ID','')
    if ticket['task_id']!=ident or not ident.startswith('B-') or '/' in ident:raise RuntimeError('Admitted parent task required')
    live=read(ROOT/'jobs'/ident/'state.json');spec=read(ROOT/'jobs'/ident/'spec.json')
    if live['status']!='running' or live['spec']!=spec or not spec['gpu'] or spec['workers']!=1:
        raise RuntimeError('Exact live one-worker GPU qualification required')
    request=read(checked(spec['stage_request']))
    if (spec['kind']!='qualification' or request['operation']!='gpu_complete_path'
        or request['card_registration']!=spec['card_registration'] or ticket['request']!=spec['stage_request']
        or spec['argv'][1:4]!=['-B','-m',PARENT_ENTRYPOINT]):raise ValueError('Wrong admitted parent operation')
    arm=ticket['arm']
    if arm not in ('parent','J','C','R_HX') or ticket['rows']!=32:raise ValueError('Exact32-row cold roster required')
    expected=Path(request['scratch_root'])/'cold-serving'/arm/'ticket.json'
    if ticket_path!=expected or ticket_path!=ticket_path.resolve():raise ValueError('Unowned cold ticket')
    command=[v.decode() for v in Path('/proc/self/cmdline').read_bytes().split(b'\0') if v]
    if command!=[spec['argv'][0],'-B','-m',ENTRYPOINT,str(ticket_path),ticket_sha]:raise ValueError('Different cold command')
    actual=process(os.getpid());parent=process(os.getppid())
    if (parent['pid']!=ticket['parent']['pid'] or parent['start_ticks']!=ticket['parent']['start_ticks']
        or parent['pgrp']!=live['child']['pgrp'] or actual['pgrp']!=parent['pgrp']
        or sorted(os.sched_getaffinity(0))!=sorted(live['cpu_affinity'])):raise RuntimeError('Cold worker left its admitted parent/group/affinity')
    parent_command=[v.decode() for v in Path('/proc',str(parent['pid']),'cmdline').read_bytes().split(b'\0') if v]
    if parent_command!=spec['argv']:raise RuntimeError('Waiting parent is not the exact admitted runner')
    cursor=parent;seen=set()
    for _ in range(64):
        if cursor['pid']==live['child']['pid']:break
        if cursor['pid'] in seen or cursor['ppid']<=1:raise RuntimeError('Cold ancestry differs')
        seen.add(cursor['pid']);cursor=process(cursor['ppid'])
    else:raise RuntimeError('Unbounded ancestry')
    for key in THREAD_KEYS:
        if os.environ.get(key)!='1':raise RuntimeError('Cold thread environment differs')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0' or os.environ.get('NVIDIA_TF32_OVERRIDE')!='0' or os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':
        raise RuntimeError('Cold precision/device environment differs')
    if bind(__file__) not in spec['sources']:raise ValueError('Unbound cold-worker source')
    check_sources(spec,request)
    from basemap.run_controller import require_active_lease
    if require_active_lease('/data/latent-basemap/.gpu_lease')['controller_id']!='structured-'+ident:
        raise RuntimeError('Cold worker has no parent GPU lease')
    scientific=read(checked(spec['card_registration']))
    if scientific['parent']!=ticket['parent_bindings'] or scientific['source_identity']['roles']!=ticket['source_roles']:
        raise ValueError('Different scientific parent or roles')
    model=ticket['pilot_model']
    if arm=='parent':
        if model is not None:raise ValueError('Parent has no new pilot model')
    elif Path(model['path'])!=ticket_path.parent/'model.pt':raise ValueError('Pilot model outside exact owned directory')
    if model is not None:checked(model)
    result_path=ticket_path.parent/'result.json'
    if result_path.exists():raise FileExistsError('Cold attempt is one-shot')
    with (ticket_path.parent/'attempt.claim').open('x') as f:
        json.dump(dict(schema='p4-cold-once-claim-v1',pid=os.getpid(),task_id=ident,ticket=dict(path=str(ticket_path),sha256=ticket_sha),request=spec['stage_request']),f,sort_keys=True);f.flush();os.fsync(f.fileno())
    sync_directory(ticket_path.parent)
    return ticket,spec,request,scientific,result_path


def run(ticket_path,ticket_sha):
    signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGALRM,signal.SIGTERM})
    started=time.monotonic();ticket,spec,request,scientific,destination=authorize(ticket_path,ticket_sha)
    authorization_seconds=time.monotonic()-started
    from . import p1_pipeline_v1 as pipeline
    began=time.monotonic();np,torch=pipeline.numerical_environment(spec)
    from .sources import Source
    from . import p4_model_assets_v2 as assets
    from .p4_training_v5 import tree_digest
    from .p1_model_assets_v2 import load_exact_state
    from .p1_environment_v1 import environment_witness
    from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
    guard,changed=pipeline.clamp_known_import_effects();guards=[guard];changes=[changed];source=None
    try:
        torch.cuda.synchronize();imports_seconds=time.monotonic()-began
        began=time.monotonic();source=Source('monet')
        guard,changed=pipeline.clamp_known_import_effects();guards.append(guard);changes.append(changed)
        if bind(source.role_path)!=ticket['source_roles']:raise ValueError('Cold source identity differs')
        role=source.role('train_A_1000000');source_open_seconds=time.monotonic()-began
        began=time.monotonic();raw=np.ascontiguousarray(role[:32]);source_rows_seconds=time.monotonic()-began
        if hashlib.sha256(raw.tobytes()).hexdigest()!=ticket['source_sha256']:raise ValueError('Cold canonical source differs from warm source')
        began=time.monotonic();parent,parent_record=assets.parent(ticket['parent_bindings'],expected_roles=ticket['source_roles'],device=torch.device('cuda:0'))
        model=None
        if ticket['arm']!='parent':
            saved=torch.load(checked(ticket['pilot_model']),map_location='cpu',weights_only=False)
            if saved['arm']!=ticket['arm'] or saved['schema']!='p4-disposable-cold-model-v1':raise ValueError('Wrong cold pilot model')
            model=assets.construct(ticket['arm'],saved['radius']).to('cuda:0');load_exact_state(model,saved['model'])
            model.eval().requires_grad_(False)
            if tree_digest(model.state_dict())!=ticket['model_state_sha256']:raise ValueError('Cold model identity differs')
        point_map=assets.PointMap(parent,model);torch.cuda.synchronize();model_load_seconds=time.monotonic()-began
        records=[]
        for state in (1,0,1):
            begun=time.monotonic();coordinates=point_map.project(raw,state=state)['coordinates'];torch.cuda.synchronize()
            seconds=time.monotonic()-begun;digest=hashlib.sha256(coordinates.tobytes()).hexdigest()
            if digest!=ticket['expected_coordinate_sha256'][str(state)]:raise ValueError('Cold/warm or s0/s1 parity differs')
            records.append(dict(state=state,seconds=seconds,coordinate_sha256=digest))
        environment=environment_witness(spec,np,torch)
        result=dict(schema='p4-fresh-process-serving-cost-v1',status='complete',arm=ticket['arm'],rows=32,
            task_id=spec['id'],ticket=dict(path=str(ticket_path),sha256=ticket_sha),request=spec['stage_request'],
            authorization_seconds=authorization_seconds,numerical_import_seconds=imports_seconds,
            source_open_seconds=source_open_seconds,canonical_source_read_seconds=source_rows_seconds,
            model_load_seconds=model_load_seconds,placements=records,source_read_seconds=source.read_seconds,source_pca_seconds=source.pca_seconds,
            source_to_first_coordinate_seconds=source_open_seconds+source_rows_seconds+model_load_seconds+records[0]['seconds'],
            process_elapsed_before_finalization_seconds=time.monotonic()-started,environment=environment,import_environment_restored=changes,
            source_sha256=ticket['source_sha256'],pilot_model=ticket['pilot_model'],parent=parent_record,
            scope='Fresh process per map, source-to-coordinate plus separate authorization/import costs. OS page cache is uncontrolled; cold-process is not cold-disk. Existing pilot32 rows; no exposed utility outcome. Parent wait and child startup/reap remain in the enclosing occupied receipt.')
        closing=source;source=None;closing.close()
        check_sources(spec,request);checked(dict(path=str(ticket_path),sha256=ticket_sha));checked(spec['card_registration'])
        checked(ticket['source_roles'])
        for key in ('model','fit','registration'):
            checked(ticket['parent_bindings'][key])
        if ticket['pilot_model'] is not None:checked(ticket['pilot_model'])
        immutable(destination,result)
    finally:
        if source is not None:source.close()
        # Keep clamps alive until process exit; never restore imported many-thread pools.
        _=guards


if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('exact ticket path and SHA required')
    run(sys.argv[1],sys.argv[2])
