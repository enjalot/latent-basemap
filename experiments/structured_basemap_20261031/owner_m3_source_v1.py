"""Reuse exact original M3 source graphs, fresh named models, native CPU evidence."""
from pathlib import Path
import sys,time,traceback,hashlib
from .durable_common import bind,checked,read,write

def run(spec,out,np,torch):
    from . import m3_components_v1 as components
    from .m3_qualification_v1 import qualify
    from .p4_training_v5 import atomic_torch_save
    from .owner_r4_assets_v1 import save_array
    scientific=read(checked(spec['scientific']));native=qualify('cpu');write(out/'retained/native-cpu.json',native);results={}
    for dataset in ('openalex','monet'):
        prior=read(checked(spec['producer_results'][dataset]))['result'];expected=scientific['source_and_roles'][dataset]
        if prior['source_identity']!=expected['source_identity']:raise ValueError('M3 source/graph/role identity differs from priorpreparedsource')
        canonical=np.load(checked(prior['canonical_input']),mmap_mode='r',allow_pickle=False);digest=hashlib.sha256()
        for start in range(0,len(canonical),4096):
            block=np.ascontiguousarray(canonical[start:start+4096]);digest.update(block.tobytes())
            if block.dtype!=np.float32 or not np.isfinite(block).all():raise ValueError('Canonical source must be finiteFP32')
        canonical._mmap.close()
        if digest.hexdigest()!=expected['canonical_source']['normalized_training_sha256']:raise ValueError('Full M3 canonical source digest mismatch')
        graph={k:np.load(checked(v),mmap_mode='r',allow_pickle=False) for k,v in prior['graph_arrays'].items()};degree=np.zeros(1000000,np.int64);total=0.;count=len(graph['left'])
        if count!=expected['graph']['directed_edges']:raise ValueError('M3 complete directedgraph count differs')
        for first in range(0,count,1000000):
            last=first+1000000;a=graph['left'][first:last];b=graph['right'][first:last];w=graph['weight'][first:last]
            if np.any(a<0) or np.any(b<0) or np.any(a>=1000000) or np.any(b>=1000000) or not np.isfinite(w).all() or np.any(w<0):raise ValueError('Invalid originalgraph')
            degree+=np.bincount(a,minlength=1000000);degree+=np.bincount(b,minlength=1000000);total+=float(w.astype(np.float64).sum())
        folder=out/'retained'/dataset;folder.mkdir();models=components.matched_models();initializers={}
        for name,model in models.items():
            path=folder/(name+'-initial.pt');atomic_torch_save(path,dict(model=model.state_dict(),kind=name,scientific=spec['scientific'],dataset=dataset,successful_updates=0));initializers[name]=bind(path)
        results[dataset]=dict(dataset=dataset,canonical_input=prior['canonical_input'],graph_arrays=prior['graph_arrays'],original_graph=prior['original_graph'],roles=prior['roles'],source_identity=prior['source_identity'],producer=spec['producer_results'][dataset],positive_endpoint_degree=save_array(folder/'positive-degree.npy',degree),positive_incident_rows=int((degree>0).sum()),zero_degree_rows=int((degree==0).sum()),graph_rows=count,graph_weight_sum_fp64=total,initializers=initializers,parameter_counts={n:sum(p.numel() for p in m.parameters()) for n,m in models.items()},reuse='Exact source/graph preparation inheritedfromP3, originalcostchargedonce; no neuralweights reused. Newverification/initializerwork chargedM3.')
        for v in graph.values():v._mmap.close()
    return dict(scientific=spec['scientific'],datasets=results,native=native,scientific_horizon_selected=None,scope='Training/source/nativeevidence only. Allsixfits and common100000/80000/59626costselection remainunadmitted; no developmentqualityopened.')

def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);start=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=run(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise
if __name__=='__main__':main(sys.argv[1])
