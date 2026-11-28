"""Canonical full-reference P3 checkpoint and intervention exports after full fits."""
from pathlib import Path
import sys,time,traceback
from .durable_common import bind,checked,read,write


def project(spec,out,np,torch):
    from . import p3_stable_field_v1 as model
    from .owner_r4_assets_v1 import save_array
    source=read(checked(spec['source_result']))['result'];data=read(checked(spec['evaluation_source']))['result'];fit=read(spec['fit_result'])['result'];roster=read(checked(spec['consumer_roster']))
    if not fit['complete'] or fit['successful_updates_each']!=163840 or set(fit['exports'])!={'0','81920','163840'}:raise ValueError('Original complete L/S horizons required')
    proto=torch.from_numpy(np.load(checked(source['source']['prototypes']),allow_pickle=False));tau=torch.from_numpy(np.load(checked(source['source']['temperatures']),allow_pickle=False));models={};raws={};bindings={};validity={};device='cuda:0'
    for update in (81920,163840):
        pair=model.initial_pair(proto,tau)
        for arm,m in zip(('L','S'),pair):
            key=f'{arm}-u{update}';b=fit['exports'][str(update)][arm]['checkpoint'];saved=torch.load(checked(b),map_location='cpu',weights_only=False)
            if saved['update']!=update or saved['source']!=spec['source_result'] or saved['implementation']!=spec['sources']['p3_stable_field_v1']:raise ValueError('Production model identity differs')
            m.load_state_dict(saved['raw']);m.eval().requires_grad_(False);effective=m.export_effective();effective.load_state_dict(saved['effective']);models[key]=effective.to(device);raws[key]=m.to(device);bindings[key]=b
    group_defs={f'{arm}-u{u}-ordinary':dict(arm=arm,update=u,intervention='ordinary',steps=[0,2,4,6] if arm=='L' and u==163840 else [6] if arm=='L' else [None]) for u in (81920,163840) for arm in ('L','S')}
    group_defs.update({'L-u163840-clamp':dict(arm='L',update=163840,intervention='clamp',steps=[6]),'L-u163840-continued':dict(arm='L',update=163840,intervention='continued',steps=[64])})
    projections={};timings={};started=time.monotonic()
    with torch.no_grad():
        for role in ('dev','calibration','reference'):
            original=data['roles'][role];values=np.load(checked(original['canonical_parent']),mmap_mode='r',allow_pickle=False);n=original['rows'];arrays={};role_start=time.monotonic()
            if values.shape!=(n,768) or values.dtype!=np.float32:raise ValueError('Canonical original role shape differs')
            for key,d in group_defs.items():
                for step in d['steps']:
                    name=f'{key}-t{step}';dest=out/'scratch'/f'{role}-{name}.npy'
                    if dest.exists():raise FileExistsError('Immutable new projection scope required')
                    arrays[name]=np.lib.format.open_memmap(dest,mode='w+',dtype=np.float32,shape=(n,35))
            for first in range(0,n,4096):
                count=min(4096,n-first);x=models['L-u163840'].common.prototypes[0].expand(4096,-1).clone();x[:count]=torch.from_numpy(np.array(values[first:first+count],copy=True)).to(device)
                with model.batch_checks():distance=model.source_distances(x,models['L-u163840'].common.prototypes)
                for key,d in group_defs.items():
                    m=models[f"{d['arm']}-u{d['update']}"];args={} if d['arm']=='S' else dict(intervention=d['intervention'])
                    with model.batch_checks():state,details=m(x,distances=distance,**args)
                    selected={None:state} if d['arm']=='S' else {s:details['path'][s] for s in d['steps']}
                    for step,v in selected.items():arrays[f'{key}-t{step}'][first:first+count]=v[:count].cpu().numpy()
                    if first==0:
                        # Effective exported tensors and raw checkpoint execute the
                        # identical registered graph on the same canonical tile.
                        with model.batch_checks():raw,rd=raws[f"{d['arm']}-u{d['update']}"](x,distances=distance,**args)
                        exact=torch.equal(raw,state)
                        if d['arm']=='L':exact=exact and all(torch.equal(rd['path'][s],details['path'][s]) for s in d['steps'])
                        if not exact:raise ValueError('Raw/effective export differs on canonical fixed tile')
                        validity[f'{role}-{key}']=dict(raw_effective_exact=True,rows=count,padded_rows=4096,source_distance_cached_same_tile=True)
                    del state,details,selected
                if first%65536==0:write(out/'progress.json',dict(role=role,complete_rows=first+count,role_rows=n,elapsed_seconds=time.monotonic()-started))
            values._mmap.close();entries={}
            for name,a in arrays.items():
                a.flush();path=Path(a.filename);a._mmap.close();entries[name]=dict(**bind(path),shape=[n,35],dtype='float32')
            projections[role]=dict(states=entries,source_role=original);timings[role]=time.monotonic()-role_start
    profiles={}
    for d in roster['profiles']:
        if d['dataset']!=source['dataset']:continue
        role='dev' if d['quality']=='primary' else 'calibration';step=d['path_step']
        if d['transform']=='clamp':step=6
        state=f"{d['arm']}-u{d['checkpoint']}-{d['transform']}-t{step}"
        profiles[d['profile_id']]=dict(definition=d,query_role=role,reference_role='reference',query_state=projections[role]['states'][state],reference_state=projections['reference']['states'][state],columns=[32,35] if d['dimension']==3 else [0,32],source_panel=data['panels'][role],model=bindings[f"{d['arm']}-u{d['checkpoint']}"])
    if len(profiles)!=16:raise ValueError('All16 original dataset profiles required')
    return dict(dataset=source['dataset'],profiles=profiles,projections=projections,models=bindings,validity=validity,seconds_by_role=timings,fit=bind(spec['fit_result']),evaluation_source=spec['evaluation_source'],scientific=spec['scientific'],consumer_roster=spec['consumer_roster'],precision='Canonical4096 paddedFP32trunk/source then qualified FP64field with once-castFP32 states. Exact cached source distances shared only within same fixed tile; ordinary/clamp/continued bothqueryandfullreference.',scope='Saved complete original checkpoints and allregistered32profile inputs acrossbothdatasets. Query-only interventions prohibited. CPUrank/source severity/nearfar/mechanism/serving still independent consumers.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);start=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=project(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
