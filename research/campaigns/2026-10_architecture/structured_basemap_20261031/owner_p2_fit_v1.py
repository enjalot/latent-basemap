"""P2 fresh paired production fits; admission supplies a measured fixed recipe.

This file does not admit work. It preserves full registered endpoints, exact
committed restart states and completed heads even if later consumers fail.
"""
from pathlib import Path
import gc
import hashlib
import json
import os
import signal
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def fit(spec,out,np,torch):
    from .p2_events_v5 import RootLaw,qualify_gpu_diagnostics
    from .p2_training_v4 import PairedRoot,clone_tree
    from .p4_training_v5 import atomic_torch_save
    from .owner_r4_assets_v1 import save_array
    scientific=read(checked(spec['scientific']));admission=read(checked(spec['production_admission']))
    cost=read(checked(admission['cost_result']))['result']
    endpoint=admission['selected_endpoint'];slice_size=admission['selected_slice']
    if endpoint not in (81920,163840) or slice_size!=cost['selected_slice']:
        raise ValueError('Prospective common endpoint/cost-selected slice differs')
    if not admission['complete_fit_forecast_admitted'] or admission['scientific']!=spec['scientific']:
        raise ValueError('Measured prospective production admission required')
    if len(cost['rungs'])!=6 or any(v['status'] not in ('complete','slice_exceeds_memory') for v in cost['rungs']):
        raise ValueError('Slice selection has missing measurements')
    prepared=read(checked(spec['graph_result']))['result'];cached_record=read(checked(spec['source_cache_result']));cached=cached_record['result']
    if prepared['identity']!=scientific['source_identity']:
        raise ValueError('Production source graph differs')
    cache_scientific=read(checked(cached_record['scientific_registration']))
    if cache_scientific['p1_source_identity']!=prepared['identity']:
        raise ValueError('Reused source identity differs')
    arrays={key:np.load(checked(value),allow_pickle=False) for key,value in prepared['arrays'].items()}
    native=read(checked(spec['native_events_result']))['result']
    if not native['all_event_fields_bitwise'] or not native['committed_exposure_and_tape_exact']:
        raise ValueError('Original counter equivalence incomplete')
    law=RootLaw(arrays['ids'],arrays['a'],arrays['b'],arrays['weights'],identity=prepared['identity'],native_library=checked(native['library']))
    if law.bindings!=prepared['law_bindings']:raise ValueError('Original law bytes changed')
    role_order=arrays['role_order'];ids=np.load(checked(cached['roles']['train_A_1000000']['ids']),allow_pickle=False)
    if not np.array_equal(ids[role_order],law.ids):raise ValueError('Stable-ID input order differs')
    if cached['canonical']['train_A_1000000']['canonical_bytes_sha256']!=read(checked(prepared['producer']))['normalized_graph_input_sha256']:
        raise ValueError('Original graph input digest differs')
    canonical=np.load(checked(cached['canonical']['train_A_1000000']),mmap_mode='r',allow_pickle=False)
    class Reader:
        def __len__(self):return len(role_order)
        def __getitem__(self,indices):return np.array(canonical[role_order[indices]],dtype=np.float32,order='C',copy=True)
    reader=Reader();device=torch.device('cuda:0')
    torch.cuda.set_per_process_memory_fraction(22*1024**3/torch.cuda.get_device_properties(0).total_memory)
    write(out/'retained/event-device-equivalence.json',qualify_gpu_diagnostics(law,device))
    identity=dict(scientific=spec['scientific'],scoring=spec['scoring'],production_admission=spec['production_admission'],
        original_graph=spec['graph_result'],source_cache=spec['source_cache_result'],native_events=spec['native_events_result'],implementation=spec['sources'])
    trainer=PairedRoot(law,reader,device=device,slice_size=slice_size,identity=identity)
    stop=[False]
    def request_stop(signum,frame):stop[0]=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    begun=time.monotonic();metrics=[];releases={}
    def persist(retain_endpoint=False):
        update=trainer.stream.successful_updates
        state=trainer.state_dict();latest=out/'retained/latest-checkpoint.pt'
        atomic_torch_save(latest,state)
        if retain_endpoint:
            destination=out/'retained'/f'paired-u{update}.pt'
            if destination.exists():destination.unlink()
            os.link(latest,destination)
        outputs={};x=torch.from_numpy(reader[np.arange(32,dtype=np.int64)]).to(device)
        for arm,root in trainer.roots.items():
            directory=out/'retained'/arm;directory.mkdir(exist_ok=True);root.eval()
            with torch.no_grad():y,z,_,_=root(x)
            label=f'u{update}' if retain_endpoint or update==0 else 'latest'
            head=directory/f'{label}-model.pt'
            atomic_torch_save(head,dict(arm=arm,successful_updates=update,model=clone_tree(root.state_dict()),identity=identity))
            outputs[arm]=dict(model=bind(head),overview=save_array(directory/(label+'-training32-overview.npy'),y.cpu().numpy()),
                code=save_array(directory/(label+'-training32-code.npy'),z.cpu().numpy()),scope='Training-head coordinates; full canonical serving/projection is a separate consumer.')
            if update==endpoint:
                model_path=directory/'model.pt'
                if model_path.exists():model_path.unlink()
                os.link(head,model_path)
            root.train()
        record=dict(successful_updates=update,required_updates=endpoint,elapsed_seconds=time.monotonic()-begun,
            checkpoint=bind(latest),exports=outputs,event_first=trainer.stream.first,event_last=trainer.stream.last,
            event_tape_sha256=trainer.stream.tape_hash.hexdigest(),replay_attempts=trainer.replay_attempts,pid=os.getpid())
        write(out/'progress.json',record);print(json.dumps(record),flush=True)
        if retain_endpoint:releases[str(update)]=dict(record,checkpoint=bind(out/'retained'/f'paired-u{update}.pt'))
        del state,x;gc.collect()
    try:
        if spec.get('resume_checkpoint'):
            trainer.restore(torch.load(checked(spec['resume_checkpoint']),map_location='cpu',weights_only=False))
        persist()
        while trainer.stream.successful_updates<endpoint and not stop[0]:
            before=trainer.stream.successful_updates
            value=trainer.step(witness=before==0 or (before+1)%1024==0 or before+1==endpoint)
            metrics.append(value)
            if len(metrics)>=256:
                with (out/'retained/update-metrics.jsonl').open('a') as handle:
                    for item in metrics:handle.write(json.dumps(item)+'\n')
                metrics=[]
            update=trainer.stream.successful_updates
            if update%8192==0 or update in (81920,163840):persist(update in (81920,163840))
        if metrics:
            with (out/'retained/update-metrics.jsonl').open('a') as handle:
                for item in metrics:handle.write(json.dumps(item)+'\n')
        if trainer.stream.successful_updates not in (81920,163840):persist()
        complete=trainer.stream.successful_updates==endpoint
        write(out/'retained/fit-completion.json',dict(status='complete' if complete else 'checkpointed',successful_updates=trainer.stream.successful_updates,
            required_updates=endpoint,releases=releases,elapsed_seconds=time.monotonic()-begun,
            exposure='Full positive endpoint and original-edge counts are in each committed checkpoint. Every accepted event digest and prescribed intermediate witness is retained.',
            next='Full canonical maps, loss/calibration diagnostics, source-faithful profiles, serving and independent claim review remain required.'))
        if not complete:raise InterruptedError('Safe checkpoint retained; registered fit horizon incomplete')
        return read(out/'retained/fit-completion.json')
    finally:canonical._mmap.close()


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=fit(spec,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-begun))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-begun,
            scientific_rejection=False));raise


if __name__=='__main__':main(sys.argv[1])
