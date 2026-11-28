"""Cold recipe parity and independent placement of fresh queries."""
import argparse, gc, importlib.util, sys
from replication_common import *
from scipy import sparse
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(C/'affine-partial-tsne-code-v1'))
import partial_core as pc

def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj);return obj

cap=module(C/'affine-totalcap-3d200-code-v1/totalcap.py','replication_cap')

def place(d,direct,nearest,cosine):
    guard(True)
    math=module(C/('affine-bounded-code-v1' if d==2 else 'affine-bounded-3d200-code-v1')/'affine_displacement.py',f'replication_affine_{d}')
    native=np.asarray(np.load(C/f'support4m-projection-v1/native-{d}d.f32.npy'),dtype=np.float64)
    initial=np.load(C/f'support4m-projection-v1/initialization-{d}d.f64.npy')
    final=np.load(C/f'support4m-refinement-v2/fits/{d}d/i{50 if d==2 else 200:05d}/anchors.f64.npy')
    scale=read(C/'support4m-projection-v1/contract.json')['scale'][str(d)]
    movement=(final-initial)/scale
    proposal,stats=math.affine_displacement(direct,native,movement,nearest,cosine,.1)
    assert np.all(stats['linear_norm']<=stats['cap_limit']+1e-12)
    affine,_=cap.totalcap(direct,proposal)
    del native,initial,final,movement;gc.collect()
    reference,shift,center,scale,_=pc.frame(d,1);fixed=pc.array_sha(reference)
    expected=read(pc.STUDY/'qualification-first.json')['dimensions'][str(d)]
    assert fixed==expected['fixed_reference_sha256']
    weight=np.exp((cosine.astype(np.float64)-cosine.astype(np.float64).max(1,keepdims=True))/.05)
    weight/=weight.sum(1,keepdims=True)
    matrix=sparse.csr_matrix((weight.ravel(),nearest.astype(np.int32).ravel(),np.arange(len(direct)+1,dtype=np.int32)*30),shape=(len(direct),4000000))
    transformed=(affine.astype(np.float64)-center)*scale-shift
    partial=pc.new_partial(transformed,reference,matrix)
    target=int(read(INTENT)['selected_maps'][str(d)]['key'].split('-i')[1])
    for step in range(0,target,5):
        guard(True);pc.optimize(partial,5)
    assert fixed==pc.array_sha(reference)
    selected,_=cap.totalcap(direct,((np.asarray(partial)+shift)/scale+center).astype(np.float32))
    assert np.isfinite(selected).all()
    maximum=float(np.linalg.norm(selected.astype(np.float64)-direct,axis=1).max());assert maximum<=5
    return affine,selected,{'dimension':d,'updates':target,'rows':len(direct),'fixed_reference_sha256':fixed,'maximum_movement':maximum}

def run(mode):
    started=time.monotonic();qualify();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert read(S/'native-complete.json')['status']=='passed'
    nearest=np.load(C/'support4m-graph-v1/placement-search/nearest.u32.npy',mmap_mode='r')[:32]
    cosine=np.load(C/'support4m-graph-v1/placement-search/cosine.f32.npy',mmap_mode='r')[:32]
    if mode=='fresh':
        assert read(S/'placement-qualification.json')['status']=='passed'
        assert read(S/'neighbors-complete.json')['status']=='passed'
        nearest=np.concatenate([nearest,np.load(S/'nearest.u32.npy')])
        cosine=np.concatenate([cosine,np.load(S/'cosine.f32.npy')])
    records={}
    for d in [2,3]:
        direct=np.load(S/f'witness-native-{d}d.f32.npy')
        if mode=='fresh':direct=np.concatenate([direct,np.load(S/f'native-{d}d.f32.npy')])
        affine,selected,record=place(d,direct,nearest,cosine)
        for kind,points in [('affine',affine),('selected',selected)]:
            expected=np.load(parent_map(d,kind),mmap_mode='r')[:32]
            np.testing.assert_array_equal(points[:32].view(np.uint32),expected.view(np.uint32))
            if mode=='fresh':np.save(S/f'{kind}-{d}d.f32.npy',points[32:])
        record['all32_old_reference_affine_and_selected_maps_bit_exact']=True
        if mode=='fresh':record['files']={f'{kind}-{d}d.f32.npy':sha(S/f'{kind}-{d}d.f32.npy') for kind in ['affine','selected']}
        records[str(d)]=record
        write(S/'placement-progress.json',{'utc':now(),'mode':mode,'dimension':d,'seconds':time.monotonic()-started})
    write(S/('placement-qualification.json' if mode=='qualify' else 'placement-complete.json'),
        {'status':'passed','utc':now(),'dimensions':records,'seconds':time.monotonic()-started,
         'quality_computed':False,'final_test_queries_used':False})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['qualify','fresh']);args=parser.parse_args()
    with threadpool_limits(limits=4):run(args.mode)
