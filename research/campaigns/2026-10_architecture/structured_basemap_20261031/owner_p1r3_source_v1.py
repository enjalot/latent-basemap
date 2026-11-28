"""P1 Round3 original PCA64 and graph-index preparation, no learned outcomes."""
from pathlib import Path
import gc,math,sys,time,traceback
from .durable_common import bind,checked,read,write


def canonical_eigenbasis(covariance,np):
    values,basis=np.linalg.eigh((covariance+covariance.T)*.5);order=np.argsort(-values,kind='stable');values=values[order];basis=basis[:,order];ties=[];begin=0
    while begin<len(values):
        end=begin+1
        while end<len(values) and values[end]==values[begin]:end+=1
        width=end-begin
        if width>1:
            q=basis[:,begin:end].copy();selected=[]
            for axis in range(len(values)):
                v=q@q[axis,:]
                for _ in range(2):
                    for w in selected:v-=np.dot(w,v)*w
                norm=float(np.sqrt(np.dot(v,v)))
                if norm>1e-12:selected.append(v/norm)
                if len(selected)==width:break
            if len(selected)!=width:raise FloatingPointError('Canonical exact-tie eigenspace basis incomplete')
            basis[:,begin:end]=np.column_stack(selected);ties.append(dict(first=begin,last=end,eigenvalue=float(values[begin])))
        for col in range(begin,end):
            pivot=int(np.argmax(np.abs(basis[:,col])))
            if basis[pivot,col]<0:basis[:,col]*=-1
        begin=end
    if not np.isfinite(values).all() or not np.isfinite(basis).all():raise FloatingPointError('Nonfinite eigensystem')
    return values,basis,ties


def pca(spec,out,np,torch):
    from .owner_r4_assets_v1 import save_array
    science=read(checked(spec['scientific']));binding=science['source']['training_canonical'];values=np.load(checked(binding),mmap_mode='r',allow_pickle=False)
    if values.shape!=(1000000,768) or values.dtype!=np.float32:raise ValueError('Fresh originalA1M PCA source required')
    n=len(values);summed=np.zeros(768,np.float64);timings={};start=time.monotonic()
    for first in range(0,n,4096):summed+=np.sum(values[first:first+4096].astype(np.float64),axis=0,dtype=np.float64)
    center=summed/n;timings['mean_seconds']=time.monotonic()-start;start=time.monotonic();cov=np.zeros((768,768),np.float64)
    for first in range(0,n,4096):
        block=values[first:first+4096].astype(np.float64)-center;cov+=block.T@block
        if first%65536==0:write(out/'progress.json',dict(stage='PCAcovariance',complete_rows=first+len(block),rows=n))
    cov/=n;cov=(cov+cov.T)*.5;timings['covariance_seconds']=time.monotonic()-start;start=time.monotonic();eigenvalues,basis,ties=canonical_eigenbasis(cov,np);basis64=basis[:,:64].copy();timings['eigh_seconds']=time.monotonic()-start;start=time.monotonic();energy=0.
    for first in range(0,n,4096):
        t=(values[first:first+4096].astype(np.float64)-center)@basis64;energy+=float(np.sum(t*t,dtype=np.float64))
    scale=math.sqrt(energy/(n*64));values._mmap.close()
    if not math.isfinite(scale) or scale<=0:raise FloatingPointError('Nonpositive/nonfinite PCA globalRMS')
    timings['scale_seconds']=time.monotonic()-start
    arrays={k:save_array(out/'retained'/(k+'.npy'),v) for k,v in dict(center_fp64=center,basis_fp64=basis64,center_fp32=center.astype(np.float32),basis_fp32=basis64.astype(np.float32),scale_fp32=np.asarray(scale,np.float32),full_eigenvalues=eigenvalues,full_eigenbasis=basis,covariance=cov).items()}
    return dict(complete=True,arrays=arrays,training_rows=n,source=binding,training_role=science['data']['training'],scale_fp64=scale,scale_fp32=float(np.float32(scale)),rank64_gap=float(eigenvalues[63]-eigenvalues[64]),exact_eigenvalue_tie_blocks=ties,basis_orthogonality_F=float(np.linalg.norm(basis64.T@basis64-np.eye(64))),timings=timings,scope='FreshPCA64 onexactoriginalA1M source. CPUFP64 fit; actualCUDAFP32 canonicalt/root caches produced separately. No code/router/quality outcomes.')


def graph(spec,out,np,torch):
    from .owner_r4_assets_v1 import save_array
    from .owner_m1_events_v1 import alias_table
    science=read(checked(spec['scientific']));source=read(checked(science['source']['original_source_assets']))['result'];cache=read(checked(science['source']['canonical_cache']))['result']
    if source['source_identity']!=science['source']['identity'] or source['canonical_input']!=science['source']['training_canonical']:raise ValueError('Original graph/source identity differs')
    def array(b,mmap=None):return np.load(checked(b),allow_pickle=False,mmap_mode=mmap)
    ids=array(source['roles']['ids']);fam=array(source['roles']['families']);left=array(source['graph_arrays']['left'],'r');right=array(source['graph_arrays']['right'],'r');weight=array(source['graph_arrays']['weight'],'r');n=len(ids)
    if n!=1000000 or np.any(weight<0) or not np.isfinite(weight).all():raise ValueError('Original finite nonnegative weighted graph required')
    allrows=len(weight);keep=(left!=right)&(fam[left]!=fam[right]);positive=keep&(weight>0);ordinals=np.flatnonzero(positive).astype(np.uint32);removed=dict(original=allrows,self=int((left==right).sum()),family_nonself=int(((left!=right)&(fam[left]==fam[right])).sum()),zero_weight=int((weight==0).sum()),sampled_positive=len(ordinals));start=time.monotonic()
    # Exclusion includes every original surviving graph row in either direction,
    # including zero-weight rows; positives keep original weighted ordinals.
    a=np.asarray(left[keep],np.uint64);b=np.asarray(right[keep],np.uint64);keys=np.empty(2*len(a),np.uint64);keys[:len(a)]=(a<<np.uint64(32))|b;keys[len(a):]=(b<<np.uint64(32))|a;del a,b,keep,positive;keys.sort(kind='quicksort');unique=np.r_[True,keys[1:]!=keys[:-1]];keys=keys[unique];del unique
    degree=np.bincount((keys>>np.uint64(32)).astype(np.int64),minlength=n);offset=np.r_[0,np.cumsum(degree,dtype=np.int64)];targets=(keys&np.uint64(0xffffffff)).astype(np.uint32);del keys,degree
    _,family_inverse,family_counts=np.unique(fam,return_inverse=True,return_counts=True);allowed=n-family_counts[family_inverse]-np.diff(offset)
    if np.any(allowed<0):raise ValueError('Family/positive exclusion double-count or corrupt union')
    arrays=dict(positive_ordinals=save_array(out/'retained/positive-original-ordinals.npy',ordinals),exclusion_offsets=save_array(out/'retained/exclusion-offsets.npy',offset),exclusion_targets=save_array(out/'retained/exclusion-targets.npy',targets),allowed_counts=save_array(out/'retained/allowed-counts.npy',allowed),stable_id_order=save_array(out/'retained/stable-ID-order.npy',np.argsort(ids,kind='stable').astype(np.int64)))
    union_edges=len(targets);del offset,targets,family_inverse,family_counts;graph_seconds=time.monotonic()-start;start=time.monotonic();threshold,alias,counts,audit=alias_table(np.array(weight[ordinals],copy=True));del ordinals
    arrays.update(alias_threshold=save_array(out/'retained/alias-threshold.npy',threshold),alias_target=save_array(out/'retained/alias-target.npy',alias),alias_acceptance53=save_array(out/'retained/alias-acceptance53.npy',counts));alias_seconds=time.monotonic()-start
    for mm in (left,right,weight):mm._mmap.close()
    # Prove the inherited4M root and new1M sources are a nested identity union.
    roles=read(checked(science['source']['roles']));root_ids=array(roles['records']['train_A_4000000']['ids']);root_order=np.sort(root_ids);place=np.searchsorted(root_order,ids);nested=bool(np.all(place<len(root_order)) and np.array_equal(root_order[place],ids))
    if not nested:raise ValueError('Declared training1M/root4M union is not nested')
    return dict(complete=True,arrays=arrays,source=science['source']['original_source_assets'],graph_arrays=source['graph_arrays'],roles=source['roles'],canonical_cache=science['source']['canonical_cache'],filter_counts=removed,negative_exclusion_union_directed=union_edges,empty_negative_complement_records=int((allowed==0).sum()),alias_audit=audit,timings=dict(graph_index_seconds=graph_seconds,alias_seconds=alias_seconds),exposure_union=dict(inherited_root_fitting_rows=4000000,new_fitting_rows=1000000,nested_exact_ID_join=True,distinct_information_union_rows=4000000,interpretation='Newevent/probe/PCA costs paidhere; inherited root costattributed once. Not5Mdistinctrecords.'),scope='Derivedexactindex ofexistinggraphandidentity, notnewrelationships; allpositive sourceweights/ordinals retained. Fresh eventstreams follow scientificregistration.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);start=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=globals()[spec['mode']](spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
