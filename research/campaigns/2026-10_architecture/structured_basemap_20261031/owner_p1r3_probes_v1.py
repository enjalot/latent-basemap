"""Original seven training-only rank-eight probe fits and hard-tree diagnostics."""
from pathlib import Path
import gc, sys, time, traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from . import p1r3_probes_v1 as probes
from .owner_r4_assets_v1 import save_array


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    start=time.monotonic();guard=threadpool_limits(1)
    try:
        from .owner_p1r3_fit_v1 import resolve_producers
        resolve_producers(spec)
        producer=read(checked(spec['fit_binding']))['result'];graph=read(checked(spec['graph_result']))['result']
        def array(b,mmap=None):return np.load(checked(b),mmap_mode=mmap,allow_pickle=False)
        t=array(producer['canonical_source']['t']);u,zeros=probes.source_u(t);del t
        left=array(graph['graph_arrays']['left'],'r');right=array(graph['graph_arrays']['right'],'r');ordinals=array(graph['arrays']['positive_ordinals'],'r')
        a=np.array(left[ordinals],copy=True);b=np.array(right[ordinals],copy=True);results={};hard_qual={};soft_qual=[]
        for name,entry in producer['exports'].items():
            membership=array(entry['path']);counts=np.bincount(membership.ravel(),minlength=31);counts[0]=len(membership)
            child=[dict(node=node,parent_rows=int(counts[node]),left_rows=int(counts[2*node+1]),right_rows=int(counts[2*node+2]),qualified=bool(min(counts[2*node+1],counts[2*node+2])>=.25*counts[node])) for node in range(15)]
            anchors=[]
            for leaf in range(15,31):
                mask=(membership[a,3]==leaf)&(membership[b,3]==leaf);anchors.append(int(len(np.unique(a[mask]))))
            qualified=all(v['qualified'] for v in child) and min(anchors)>=2048
            hard_qual[name]=dict(qualified=qualified,children=child,leaf_positive_anchors=anchors,scope='All original1M training rows and complete retained positive graph; no192-update load gate.')
            kinds=['soft'] if producer['stage']=='warm' else ['soft','hard'] if producer['successful_updates_each']==20480 else ['hard']
            for kind in kinds:
                key=('common' if name=='warm' else name) if kind=='soft' else name+'-hard'
                if kind=='hard' and not qualified:
                    results[key]=dict(status='undefined_hard_tree_unqualified',hard_qualification=hard_qual[name],scientific_rejection=False);continue
                if producer['stage']=='warm' and not qualified:
                    results[key]=dict(status='undefined_initializer_tree_unqualified',hard_qualification=hard_qual[name],scientific_rejection=False);soft_qual.append(False);continue
                weights=array(entry['soft']) if kind=='soft' else np.eye(16,dtype=np.float32)[membership[:,3]-15]
                begin=time.monotonic();mean,basis,audit,mean64,basis64=probes.fit(u,weights);residual=probes.residuals(u,mean,basis);rounded=residual.astype(np.float32)
                if not np.isfinite(residual).all() or not np.isfinite(rounded).all():raise FloatingPointError('Probe residual nonfinite')
                folder=out/'retained'/key;folder.mkdir();arrays={k:save_array(folder/(k+'.npy'),v) for k,v in dict(mean_fp32=mean,basis_fp32=basis,mean_fit_fp64=mean64,basis_fit_fp64=basis64,residuals_fp64=residual,residuals_fp32=rounded).items()}
                results[key]=dict(status='complete',kind=kind,qualified=audit['qualified'],audit=audit,**arrays,FP32_residual_max_drift=float(np.max(np.abs(residual-rounded.astype(np.float64)))),residual_min=float(residual.min()),residual_max=float(residual.max()),zero_residual_entries=int((residual==0).sum()),fit_and_residual_seconds=time.monotonic()-begin,hard_qualification=hard_qual[name])
                if kind=='soft':soft_qual.append(audit['qualified'])
                del weights,mean,basis,mean64,basis64,residual,rounded;gc.collect();write(out/'progress.json',dict(completed=list(results),elapsed_seconds=time.monotonic()-start))
            del membership;gc.collect()
        for value in (left,right,ordinals):value._mmap.close()
        write(out/'result.json',dict(status='complete',result=dict(probes=results,hard_qualification=hard_qual,all_soft_probes_qualified=all(soft_qual),all_hard_trees_qualified=all(v['qualified'] for v in hard_qual.values()),source_zero_norm_rows=zeros,fit=spec['fit_binding'],scientific=spec['scientific'],canonical_source=producer['canonical_source'],scope='Only original common soft, two midpoint soft/two midpoint hard, and two final hard probes. Hard diagnostics undefined if original actual hard tree fails; no dropped/refitted leaves, alternate rank or initializer. Source-trained probe error is a proxy, not unseen neighbor quality.'),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
