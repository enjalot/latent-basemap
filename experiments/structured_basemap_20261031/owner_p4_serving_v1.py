"""Repair the P4 fresh-process serving check using retained pilot weights.

No new optimization or utility outcomes. Each map gets a fresh process under
one owner-queue GPU lease, measured by the outer supervisor.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
from .durable_common import read, write, bind, checked, PYTHON, MODULE


def child(spec_path,ticket_path,destination):
    started=time.monotonic();spec=read(spec_path);ticket=read(ticket_path)
    scientific=read(checked(spec['scientific']))
    if ticket['parent_bindings']!=scientific['parent'] or ticket['source_roles']!=scientific['source_identity']['roles']:
        raise ValueError('Different scientific parent/source')
    # Descriptive strings, booleans and source-support metadata are not file bindings.
    for key in ('model','fit','registration'):checked(ticket['parent_bindings'][key])
    checked(ticket['source_roles'])
    from .owner_r4_worker_v2 import environment
    np,torch,guard=environment(True)
    from .sources import Source
    from . import p4_model_assets_v2 as assets
    from .p4_training_v5 import tree_digest
    from .p1_model_assets_v2 import load_exact_state
    from .p1_pipeline_v1 import clamp_known_import_effects
    extra_guard,_=clamp_known_import_effects()
    torch.cuda.synchronize();imports=time.monotonic()-started
    source=Source('monet');extra_guard,_=clamp_known_import_effects()
    try:
        source_started=time.monotonic()
        if bind(source.role_path)!=ticket['source_roles']:raise ValueError('Source identity differs')
        raw=np.ascontiguousarray(source.role('train_A_1000000')[:32])
        if hashlib.sha256(raw.tobytes()).hexdigest()!=ticket['source_sha256']:raise ValueError('Canonical source bytes differ')
        source_seconds=time.monotonic()-source_started
        loading=time.monotonic()
        parent,parent_record=assets.parent(ticket['parent_bindings'],expected_roles=ticket['source_roles'],device=torch.device('cuda:0'))
        model=None
        if ticket['arm']!='parent':
            saved=torch.load(checked(ticket['pilot_model']),map_location='cpu',weights_only=False)
            if saved['arm']!=ticket['arm'] or saved['schema']!='p4-disposable-cold-model-v1':raise ValueError('Wrong retained pilot')
            model=assets.construct(ticket['arm'],saved['radius']).to('cuda:0')
            load_exact_state(model,saved['model']);model.eval().requires_grad_(False)
            if tree_digest(model.state_dict())!=ticket['model_state_sha256']:raise ValueError('Pilot model state differs')
        point_map=assets.PointMap(parent,model);torch.cuda.synchronize();load_seconds=time.monotonic()-loading
        records=[];dest=Path(destination);dest.mkdir(parents=True,exist_ok=True)
        for index,state in enumerate((1,0,1)):
            t=time.monotonic();coordinates=point_map.project(raw,state=state)['coordinates'];torch.cuda.synchronize()
            elapsed=time.monotonic()-t;digest=hashlib.sha256(coordinates.tobytes()).hexdigest()
            if digest!=ticket['expected_coordinate_sha256'][str(state)]:raise ValueError('Fresh-process/warm or state-switch parity differs')
            path=dest/f'coordinates-{index}-s{state}.npy';np.save(path,coordinates,allow_pickle=False)
            records.append(dict(state=state,seconds=elapsed,coordinate_sha256=digest,coordinates=bind(path)))
        for key in ('model','fit','registration'):checked(ticket['parent_bindings'][key])
        write(dest/'result.json',dict(status='complete',arm=ticket['arm'],rows=32,original_ticket=bind(ticket_path),
            parent=parent_record,pilot_model=ticket['pilot_model'],placements=records,imports_seconds=imports,
            source_seconds=source_seconds,model_load_seconds=load_seconds,elapsed_seconds=time.monotonic()-started,
            source_to_first_coordinate_seconds=source_seconds+load_seconds+records[0]['seconds'],
            scope='Fresh process per map; exact saved pilot parity, no training or utility outcome; OS page cache uncontrolled.'))
    finally:source.close()


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    records={};started=time.monotonic()
    for arm in ('parent','J','C','R_HX'):
        ticket=checked(spec['tickets'][arm]);dest=out/'retained'/arm
        with (out/'retained'/f'{arm}.log').open('w') as log:
            subprocess.run([PYTHON,'-B','-m',MODULE+'.owner_p4_serving_v1',path,str(ticket),str(dest)],stdout=log,stderr=subprocess.STDOUT,check=True)
        records[arm]=read(dest/'result.json')
        write(out/'progress.json',dict(completed_maps=list(records),required_maps=['parent','J','C','R_HX']))
    write(out/'result.json',dict(status='complete',result=dict(maps=records,elapsed_seconds=time.monotonic()-started,
        scientific_comparison_complete=False,repair='Only model, fit and registration are parent file bindings; all four original pilot coordinate hashes preserved.')))

if __name__=='__main__':
    if len(sys.argv)==2:main(sys.argv[1])
    else:child(*sys.argv[1:])
