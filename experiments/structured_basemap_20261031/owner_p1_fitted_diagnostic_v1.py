"""Descriptive R1 own-code first accepted pack, without updating any model."""
from pathlib import Path
import hashlib
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def evaluate(spec,out,np,torch):
    from . import p1_components as components,p1_routing_assets_v1 as routing
    from .owner_r4_assets_v1 import save_array
    scientific=read(checked(spec['scientific']));reuse=read(checked(spec['reuse_registration']))
    producer=read(checked(reuse['code_result']))['result'];cached=read(spec['cache_result'])['result']
    stream=routing.global_stream(reuse['graph'],'cuda:0','code');pack=stream.next();digest=pack.digest()
    tape=Path(reuse['code_result']['path']).parent/'retained/fit/accepted-packs.sha256'
    if bind(tape)['sha256']!=reuse['code_event_tape']:raise ValueError('Accepted code tape identity differs')
    with tape.open('rb') as handle:
        if handle.read(32).hex()!=digest:raise ValueError('Reconstructed first pack differs from accepted fit')
    endpoints=torch.cat((pack.anchor[:,None],pack.positive[:,None],pack.negative),1)
    rows,inverse=torch.unique(endpoints.reshape(-1),sorted=True,return_inverse=True)
    source=np.load(checked(cached['canonical']['train_A_1000000']),mmap_mode='r',allow_pickle=False)
    x=np.ascontiguousarray(source[rows.cpu().numpy()]);source._mmap.close()
    input_hashes=[hashlib.sha256(memoryview(v).cast('B')).digest() for v in x]
    tensors=torch.as_tensor(x,device='cuda:0');records={}
    save_array(out/'retained/event-endpoints.npy',endpoints.cpu().numpy())
    save_array(out/'retained/negative-present.npy',pack.negative_present.cpu().numpy())
    with torch.no_grad():
        for update in (0,40960,81920):
            binding=reuse['code_exports'][str(update)]
            if producer['exports'][f'learned32-u{update}.pt']!=binding:raise ValueError('Own-code export identity differs')
            saved=torch.load(checked(binding),map_location='cpu',weights_only=False)
            model=components.Code(32,1729).to('cuda:0');model.load_state_dict(saved['model']);model.eval().requires_grad_(False)
            raw=model(tensors);values=raw[inverse].reshape(*endpoints.shape,32)
            loss,stats=components.sampled_code_loss(values[:,0],values[:,1],values[:,2:],pack.negative_present)
            anchor=values[:,0];mean=anchor.mean(0);mean_penalty=(mean*mean).sum();variance=stats['anchor_total_variance'];variance_penalty=(variance-1)**2
            array=raw.cpu().numpy();a=anchor.double().cpu().numpy();a-=a.mean(axis=0)
            eigen=np.linalg.eigvalsh((a.T@a)/len(a));eigen=np.maximum(eigen,0)[::-1];total=eigen.sum()
            positive=eigen[eigen>0]/total if total>0 else np.array([],np.float64)
            groups={}
            for value,input_hash in zip(array,input_hashes):groups.setdefault(value.tobytes(),set()).add(input_hash)
            collision_groups=[v for v in groups.values() if len(v)>1]
            records[str(update)]=dict(model=binding,ranking_loss=float(stats['ranking']),anchor_mean_penalty=float(mean_penalty),
                anchor_total_variance=float(variance),anchor_total_variance_penalty=float(variance_penalty),total_loss=float(loss),regularizer_coefficient=.01,
                rank_effective_spectrum=dict(covariance_eigenvalues=eigen.tolist(),entropy_effective_rank=float(np.exp(-(positive*np.log(positive)).sum())) if len(positive) else 0.,
                    participation_rank=float(total*total/(eigen*eigen).sum()) if total>0 else 0.,scope='FP64 covariance of this fixed1024-anchor event pack; descriptive, repeated anchor events preserved'),
                nonfinite_values=int((~np.isfinite(array)).sum()),distinct_input_hashes=len(set(input_hashes)),unique_record_endpoints=len(rows),
                exact_code_collision_groups_between_distinct_inputs=len(collision_groups),distinct_inputs_in_collision_groups=sum(len(v) for v in collision_groups),
                coordinates=save_array(out/'retained'/f'code-u{update}.npy',array))
            if not np.isfinite(array).all() or not torch.isfinite(loss):raise FloatingPointError('Nonfinite own-code diagnostic')
            del model,saved,raw,values
    return dict(states=records,accepted_pack_sha256=digest,accepted_tape=bind(tape),graph=reuse['graph'],
        scientific=spec['scientific'],registration=scientific['code_diagnostics']['fitted'],negative_empty_occurrences=int((~pack.negative_present).sum()),
        scope='Exact first accepted1024-positive-item training pack, three saved code states. No optimizer steps, new negatives, hidden full-reference score or independent validation. R4 producer inherited once; this consumer charged to R1.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=evaluate(spec,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
