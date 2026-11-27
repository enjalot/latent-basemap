"""Durable original M3 fit around the qualified fixed-shape Trial.

Fresh initializers, original events/loss/optimizer and650874 LR horizon. No
development scoring or objective selection occurs inside the fitting process.
"""
from pathlib import Path
import gc
import os
import resource
import signal
import sys
import time
import traceback
from .durable_common import bind,checked,read,write
from .owner_m3_fast_cost_v9 import Trial,tensor_digest,configure,compile_counts


class ScheduledTrial(Trial):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.completed_rank_boundaries=[]
        self.completed_graph_passes=0

    def step(self):
        event=super().step()
        # A pass completes when its tail is consumed, even if AMP skips it.
        # The base step resets an exhausted sampler before the next pack.
        if self.sampler.pos_idx>=self.sampler.n_pos:self.completed_graph_passes+=1
        return event

    def state(self):
        value=super().state()
        value['schedule_state']=dict(completed_rank_boundaries=list(self.completed_rank_boundaries),
            completed_graph_passes=self.completed_graph_passes)
        return value

    def restore(self,value):
        super().restore(value)
        schedule=value['schedule_state']
        self.completed_rank_boundaries=list(schedule['completed_rank_boundaries'])
        self.completed_graph_passes=int(schedule['completed_graph_passes'])
        if self.rank_version!=len(self.completed_rank_boundaries)-1:
            raise ValueError('Saved refresh ordinal/marker disagree')

    def refresh_due(self,boundaries):
        if self.accepted not in boundaries or self.accepted in self.completed_rank_boundaries:
            return None
        ordinal=boundaries.index(self.accepted)
        if ordinal!=len(self.completed_rank_boundaries):
            raise ValueError('Missing earlier registered refresh')
        self.rank_version=ordinal
        seconds=self.rank()
        self.completed_rank_boundaries.append(self.accepted)
        return dict(successful_update=self.accepted,ordinal=ordinal,seconds=seconds)


def exposure_history(trial,family_index,family_count,np):
    """Exact observed exposure; no new events or model computation."""
    result={}
    for label,prefix in (('accepted',''),('attempted','attempted_')):
        edges=getattr(trial,prefix+'edge_counts')
        positive=getattr(trial,prefix+'positive_counts')
        negative=getattr(trial,prefix+'negative_counts')
        masks={'positive':positive>0,'negative':negative>0}
        masks['union']=masks['positive']|masks['negative']
        pos_occ=int(positive.sum(dtype=np.uint64));neg_occ=int(negative.sum(dtype=np.uint64))
        pairs=int(edges.sum(dtype=np.uint64))
        if pos_occ!=2*pairs or neg_occ%2:
            raise AssertionError('Exposure endpoint occurrence accounting differs')
        result[label]=dict(positive_pairs=pairs,negative_pairs=neg_occ//2,
            total_pairs=pairs+neg_occ//2,positive_endpoint_occurrences=pos_occ,
            negative_endpoint_occurrences=neg_occ,
            distinct_directed_positive_edges=int(np.count_nonzero(edges)),
            rows={k:int(np.count_nonzero(v)) for k,v in masks.items()},
            families={k:int(np.count_nonzero(np.bincount(family_index[v],
                minlength=family_count))) for k,v in masks.items()})
    return dict(counts=result,training_families=family_count,
        scope='Distinct row/family union counts positive and negative endpoints separately; '
              'positive directed edges count graph identities, negative pairs count events. '
              'Accepted excludes skipped optimizer updates; attempted includes them.')


def run(spec,out,np,torch):
    from .p4_training_v5 import atomic_torch_save
    from .numpy_checkpoint_v1 import stream_arrays
    from .p2_training_v4 import clone_tree
    from .owner_r4_assets_v1 import save_array
    admission=read(checked(spec['production_admission']))
    if not admission.get('production_authorized'):
        raise ValueError('Prospective complete-card production admission required')
    selected=int(admission['selected_successful_updates'])
    if selected not in (100000,80000,59626) or selected!=spec['successful_updates']:
        raise ValueError('Original common endpoint differs')
    if spec['numerical_identity']!=admission['numerical_identity']:
        raise ValueError('Numerical identity differs')
    source=read(checked(spec['source_result']))['result']['datasets'][spec['dataset']]
    start=time.monotonic();stop=[False]
    signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True))
    signal.signal(signal.SIGINT,lambda *_:stop.__setitem__(0,True))
    trial=ScheduledTrial(source,spec['arm'],spec['dataset'],np,torch)
    families=np.load(checked(source['roles']['families']),mmap_mode='r')
    unique_families,family_index=np.unique(families,return_inverse=True)
    family_count=len(unique_families)
    if len(family_index)!=1000000 or family_count!=source['roles']['parent']['families']:
        raise ValueError('Authenticated training-family exposure population differs')
    del families,unique_families
    boundaries=[u for u in (0,29813,59626,89439) if u<=selected]
    checkpoints,exports,refreshes,history=[],{},[],[]
    if spec.get('resume_checkpoint'):
        saved=torch.load(checked(spec['resume_checkpoint']),map_location='cpu',weights_only=False)
        if saved['identity']!=dict(scientific=spec['scientific'],numerical_identity=spec['numerical_identity'],
                dataset=spec['dataset'],arm=spec['arm'],successful_updates=selected):
            raise ValueError('Resume identity differs')
        trial.restore(saved['state'])
        exports=saved['exports'];refreshes=saved['refreshes'];history=saved['history']
        del saved
    else:
        hashes={name:tensor_digest(value) for name,value in trial.model.state_dict().items()}
        write(out/'retained/initial-tensor-hashes.json',dict(initializer=source['initializers'][spec['arm']],
            tensor_hashes=hashes,model_parameters=sum(p.numel() for p in trial.model.parameters())))
        initial_refresh=trial.refresh_due(boundaries)
        refreshes.append(initial_refresh)
        iter(trial.sampler)
    identity=dict(scientific=spec['scientific'],numerical_identity=spec['numerical_identity'],
        dataset=spec['dataset'],arm=spec['arm'],successful_updates=selected)

    def progress(event=None):
        write(out/'progress.json',dict(dataset=spec['dataset'],arm=spec['arm'],successful_updates=trial.accepted,
            required_updates=selected,attempted_updates=trial.attempted,skipped_updates=trial.skips,
            event_chain=trial.chain,completed_rank_boundaries=trial.completed_rank_boundaries,
            completed_graph_passes=trial.completed_graph_passes,elapsed_seconds=time.monotonic()-start,
            last_event=event,exports=exports,latest_checkpoint=checkpoints[-1] if checkpoints else spec.get('resume_checkpoint')))

    def checkpoint(path):
        if path.exists():
            raise FileExistsError('Saved continuation identity already exists: '+str(path))
        t=time.monotonic();state=trial.state()
        payload=dict(schema='m3-complete-continuation-v1',identity=identity,state=state,
            exports=exports,refreshes=refreshes,history=history)
        atomic_torch_save(path,stream_arrays(payload))
        del payload,state
        entry=dict(successful_update=trial.accepted,attempted_updates=trial.attempted,
            checkpoint=bind(path),seconds=time.monotonic()-t)
        checkpoints.append(entry)
        write(out/'restart.json',dict(identity=identity,**entry))
        gc.collect()
        return entry

    def export():
        u=trial.accepted;folder=out/'retained'/('u'+str(u));folder.mkdir(exist_ok=True)
        model_path=folder/'model.pt'
        atomic_torch_save(model_path,dict(model=clone_tree(trial.model.state_dict()),accepted=u,
            numerical_identity=spec['numerical_identity'],scientific=spec['scientific'],cost_only=False,
            dataset=spec['dataset'],arm=spec['arm'],event_chain=trial.chain))
        coordinates=trial.canonical(trial.resident).cpu().numpy()
        coordinate_binding=save_array(folder/'training-coordinates.npy',coordinates)
        del coordinates
        # Exact exposure arrays remain available for an independent CPU consumer.
        exposure={key:save_array(folder/(key+'.npy'),getattr(trial,key)) for key in
            ('edge_counts','positive_counts','negative_counts','attempted_edge_counts',
             'attempted_positive_counts','attempted_negative_counts')}
        exposure_path=folder/'exposure.json'
        write(exposure_path,dict(arrays=exposure,source=spec['source_result'],dataset=spec['dataset'],
            successful_updates=u,attempted_updates=trial.attempted,skips=trial.skips,event_chain=trial.chain,
            scope='Raw exact accepted and attempted counts; scientific exposure floors are assessed by the mandatory CPU consumer.'))
        exports[str(u)]=dict(model=bind(model_path),training_coordinates=coordinate_binding,
            exposure=bind(exposure_path),successful_updates=u)

    progress()
    while trial.accepted<selected:
        if stop[0] or time.monotonic()-start>=spec['seconds']-30:
            checkpoint(out/'scratch'/('stop-u'+str(trial.accepted)+'-a'+str(trial.attempted)+'.pt'));progress()
            return dict(training_complete=False,checkpointed=True,successful_updates=trial.accepted,
                required_updates=selected,restart=bind(out/'restart.json'),exports=exports,
                scientific_rejection=False,reason='Bounded stop; continuation requires a separately admitted task.')
        event=trial.step()
        graph_tail=trial.sampler.pos_idx>=trial.sampler.n_pos
        refresh=None
        if event['accepted']:
            refresh=trial.refresh_due(boundaries)
            if refresh is not None:refreshes.append(refresh)
        if ((event['accepted'] and trial.accepted%1024==0) or graph_tail or refresh is not None
                or trial.accepted in (50000,selected)):
            history.append(dict(event=event,completed_graph_passes=trial.completed_graph_passes,
                completed_rank_boundaries=list(trial.completed_rank_boundaries),graph_tail=graph_tail,
                accepted_positive_pairs=int(trial.edge_counts.sum(dtype=np.uint64)),
                accepted_positive_rows=int(np.count_nonzero(trial.positive_counts)),
                accepted_directed_edges=int(np.count_nonzero(trial.edge_counts)),
                attempted_positive_pairs=int(trial.attempted_edge_counts.sum(dtype=np.uint64)),
                exposure=exposure_history(trial,family_index,family_count,np)))
        if event['accepted']:
            if trial.accepted in (50000,selected):
                export()
                checkpoint(out/'retained'/('continuation-u'+str(trial.accepted)+'.pt'))
            elif trial.accepted%4096==0:
                checkpoint(out/'scratch'/('rolling-u'+str(trial.accepted)+'.pt'))
        if trial.attempted%256==0:progress(event)
    if trial.completed_rank_boundaries!=boundaries:
        raise AssertionError('Original endpoint rank-refresh roster incomplete')
    if str(selected) not in exports:
        raise AssertionError('Final saved inference product missing')
    write(out/'retained/history.json',dict(records=history,refreshes=refreshes,
        interpretation='Bounded1024-update and refresh/endpoint history. Exact every-attempt event tape remains in complete continuation states.'))
    progress()
    return dict(training_complete=True,analysis_complete=False,dataset=spec['dataset'],arm=spec['arm'],
        successful_updates=trial.accepted,attempted_updates=trial.attempted,skipped_updates=trial.skips,
        exports=exports,checkpoints=checkpoints,refreshes=refreshes,event_chain=trial.chain,
        history=bind(out/'retained/history.json'),source=spec['source_result'],identity=identity,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        host_process_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        compiler=compile_counts(),elapsed_seconds=time.monotonic()-start,
        required_remaining=['Accepted row/directed-weight exposure, all registered profiles/cohorts/tails/uncertainty',
            'Final-fit mechanism diagnostics, complete serving/index/payload and independent scientific review'],
        scope='One original fresh fit and registered50000/final products. No development quality used for training or endpoint selection; fit completion is not card completion.')


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    configure(out);start=time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        np,torch,guard=environment(spec)
        torch.use_deterministic_algorithms(True,warn_only=False)
        torch._dynamo.config.recompile_limit=64
        torch._dynamo.config.fail_on_recompile_limit_hit=True
        result=run(spec,out,np,torch)
        write(out/'result.json',dict(status='complete' if result['training_complete'] else 'checkpointed',
            result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),
            scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
