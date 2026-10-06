"""Optional closed split composite: learned96 grouping and PCA192 retrieval.

No pickle, encoder, fitted state updates, external coordinate input, or fallback.
The runtime does not register itself with the canonical stored-lens API.
"""
import hashlib,json,pathlib
import numpy as np
import torch
import torch.nn.functional as F
import scipy
from threadpoolctl import threadpool_info
from . import assignment

SCHEMA='experimental-split-small-cluster96-pca192-v1'
INPUT='7753f085ca987fa9a1123f848e3c53d527aee367399e7f20a22bc14dc5a1ffc3'
RUNTIME={'numpy':'2.4.4','torch':'2.11.0+cu128','scipy':'1.17.1','torch_threads':4,'interop_threads':1,'device':'cpu','autocast':False}
DISPLAY={'kind':'residual_bottleneck_display','input':'stored_FP16_decoded_FP32_unchanged','dimension':1536,'hidden':512,'neck':256,'layers':3,'padding':'zero_to256_then_truncate','postprojection':'none','outputs':{'display2':2,'display3':3},'arithmetic':'Torch_CPU_FP32_F.linear_relu_residual'}
PCA={'kind':'centered_PCA','input':'NumPy_FP32_row_L2_normalize_eps1e-30_zero_input_reject','dimension':1536,'width':192,'fit_rows':50000,'whitening':False,'padding':'repeat_first_to256_then_truncate','postprojection':'NumPy_FP32_unit_eps1e-30_zero_projection_stays_zero','output':'retrieval192_unit','arithmetic':'NumPy_FP32_center_then_full192_GEMM'}

def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def array_digest(a):return digest({'dtype':a.dtype.str,'shape':list(a.shape),'bytes_sha256':hashlib.sha256(a.tobytes()).hexdigest()})
def runtime_for(blas):
    require(type(blas) is int and blas in [1,4],'Explicit closed BLAS policy required')
    return {**RUNTIME,'BLAS_threads':blas}
def runtime(blas):
    require(str(torch.__version__)==RUNTIME['torch'] and np.__version__==RUNTIME['numpy'] and scipy.__version__==RUNTIME['scipy'],'Numerical library version changed')
    require(torch.get_num_threads()==4 and torch.get_num_interop_threads()==1 and not torch.cuda.is_initialized(),'CPU thread/device context changed')
    expected=runtime_for(blas)['BLAS_threads'];pools=threadpool_info();blas=[p for p in pools if p['user_api']=='blas']
    require(blas and all(p['num_threads']==expected for p in blas),'Declared manifest BLAS context required')
    return pools
def path(root,name):
    require(isinstance(name,str) and pathlib.Path(name).name==name and name not in ['.','..'],'Flat relative asset required')
    p=root/name;require(p.resolve().parent==root.resolve() and not p.is_symlink(),'Asset escapes bundle');return p
def numeric(p,limit=32*1024**2):
    import zipfile
    require(p.stat().st_size<=limit,'Numeric archive too large')
    with zipfile.ZipFile(p) as f:require(sum(i.file_size for i in f.infolist())<=limit and len({i.filename for i in f.infolist()})==len(f.infolist()),'Archive uncompressed bound/duplicate entries')
    with np.load(p,allow_pickle=False) as z:
        out={k:z[k].copy() for k in z.files}
    require(all(a.dtype.kind in 'fiu' and np.isfinite(a).all() for a in out.values()),'Only finite numeric arrays allowed')
    return out
def shapes():
    s={}
    for key,ni,no in [('trunk.proj_in',1536,512),('trunk.down.0',512,256),('trunk.blocks.0.0',256,256),('trunk.blocks.1.0',256,256),('trunk.up.0',256,512),('display2',512,2),('display3',512,3),('retrieval',512,96)]:
        s[key+'.weight']=(no,ni);s[key+'.bias']=(no,)
    return s
def unit(x):
    norms=np.linalg.norm(x,axis=1,keepdims=True);require(np.isfinite(norms).all(),'Nonfinite projection norm')
    return x/np.maximum(norms,np.float32(1e-30))
NETWORK={**DISPLAY,'outputs':{'display2':2,'display3':3,'cluster96_unit':96},'rich_postprojection':'NumPy_FP32_unit_eps1e-30_zero_projection_stays_zero'}

def identities(m):
    base={'input_contract':m['input_contract'],'runtime':m['runtime'],'runtime_code':m['runtime_code']}
    return {name:digest({**base,'output':name,'branch':m['branches'][branch],'weights_sha256':m['files'][m['branches'][branch]['weights']]['sha256']}) for name,branch in [('display2','network'),('display3','network'),('cluster96_unit','network'),('retrieval192_unit','pca')]}

class CompositeLens:
    def __init__(self,root,*,manifest_sha256):
        self.root=pathlib.Path(root);require(sha(self.root/'manifest.json')==manifest_sha256,'Caller-pinned manifest changed')
        m=json.loads((self.root/'manifest.json').read_text());self.manifest=m;self.blas=m['runtime']['BLAS_threads'];runtime(self.blas)
        require(m['schema']==SCHEMA and m['status']=='EXPERIMENTAL_UNQUALIFIED_EXPORT' and m['default_promotion'] is False,'Closed experimental schema required')
        require(m['feature_contract']=={'assignment':'cluster96_unit','retrieval':'retrieval192_unit','display':['display2','display3']},'Output role contract changed')
        require(m['input_contract']==INPUT and m['runtime']==runtime_for(self.blas) and set(m['branches'])=={'network','pca'},'Input/runtime/branch mismatch')
        here=pathlib.Path(__file__).parent
        require(m['runtime_code']=={n:sha(here/n) for n in ['composite.py','assignment.py']},'Composite runtime code changed')
        require({k:v for k,v in m['branches']['network'].items() if k!='weights'}==NETWORK and {k:v for k,v in m['branches']['pca'].items() if k!='weights'}==PCA,'Branch arithmetic/padding changed')
        require(set(m['files'])=={'network.npz','pca.npz','cluster96.npz'} and m['branches']['network']['weights']=='network.npz' and m['branches']['pca']['weights']=='pca.npz','Closed asset inventory required')
        for name,spec in m['files'].items():
            p=path(self.root,name);require(p.stat().st_size==spec['bytes'] and sha(p)==spec['sha256'],'Asset hash/size changed')
        self.coordinate_identities=identities(m);require(m['coordinate_identities']==self.coordinate_identities,'Coordinate identity mismatch')
        display=numeric(self.root/'network.npz');s=shapes();require(set(display)==set(s) and all(a.dtype==np.float32 and a.shape==s[k] for k,a in display.items()),'Display tensor contract')
        self.weights={k:torch.from_numpy(v) for k,v in display.items()}
        pca=numeric(self.root/'pca.npz');require(set(pca)=={'mean','basis'} and pca['mean'].shape==(1536,) and pca['basis'].shape==(1536,192) and all(a.dtype==np.float32 for a in pca.values()),'PCA tensor contract')
        self.mean,self.basis=pca['mean'],pca['basis'];self.cluster=numeric(self.root/'cluster96.npz');c=m['cluster'];a=self.cluster
        require(c['arrays_sha256']==m['files']['cluster96.npz']['sha256'],'Grouping file identity mismatch')
        require(c['projection_identity']==self.coordinate_identities['cluster96_unit'] and c['projection']=='cluster96_unit' and c['assignment_batch']==128 and c['neighbors']==5 and c['tie_order']=='original_fit_position','Grouping geometry mismatch')
        require(set(a)=={'references','positions','leaf','parent_map'} and a['references'].shape==(10000,96) and a['references'].dtype==np.float32,'Reference shape/type')
        require(a['positions'].dtype.kind in 'iu' and np.array_equal(a['positions'],np.arange(10000)),'Only original full partition supported')
        require(a['leaf'].shape==(10000,) and a['leaf'].dtype.kind in 'iu' and a['parent_map'].ndim==1 and a['parent_map'].dtype.kind in 'iu','Integer partition vectors required')
        require((a['leaf']>=0).all() and a['leaf'].max()<len(a['parent_map']) and (a['parent_map']>=0).all() and len(a['parent_map'])<=10000,'Invalid labels/parents')
        norms=np.linalg.norm(a['references'],axis=1);require(np.all((norms==0)|(np.abs(norms-1)<2e-6)),'Reference must already be unit-or-zero; no second normalization')
        require(set(c['thresholds'])=={'leaf80','leaf50','parent80'},'Frozen threshold set')
        for cut in c['thresholds'].values():require(0<=cut['confidence']<=1 and np.isfinite(cut['radius']) and cut['radius']>=0,'Invalid confidence threshold')
        require(c['identity']==digest({k:v for k,v in c.items() if k!='identity'}),'Cluster identity changed')
    def _input(self,raw,contract):
        require(contract==INPUT,'Stored embedding contract required')
        require(isinstance(raw,np.ndarray) and raw.dtype==np.float32 and raw.ndim==2 and raw.shape[1]==1536 and len(raw)<=4096 and np.isfinite(raw).all(),'Expected finite bounded stored FP32 rows')
        require(np.array_equal(raw,raw.astype('f2').astype('f4')),'Only stored FP16 decoded to FP32 supported')
        require((np.linalg.norm(raw,axis=1)>0).all(),'Zero source row not valid for this PCA contract');runtime(self.blas)
    def _display(self,raw):
        out={key:np.empty((len(raw),d),'f4') for key,d in [('display2',2),('display3',3),('cluster96_unit',96)]};w=self.weights
        def linear(x,k):return F.linear(x,w[k+'.weight'],w[k+'.bias'])
        with torch.inference_mode(),torch.autocast('cpu',enabled=False):
            for lo in range(0,len(raw),256):
                rows=raw[lo:lo+256];x=np.zeros((256,1536),'f4');x[:len(rows)]=rows;h=F.relu(linear(torch.from_numpy(x),'trunk.proj_in'));h=F.relu(linear(h,'trunk.down.0'))
                for i in range(2):h=h+F.relu(linear(h,f'trunk.blocks.{i}.0'))
                h=F.relu(linear(h,'trunk.up.0'))
                for key in out:out[key][lo:lo+len(rows)]=linear(h,'retrieval' if key=='cluster96_unit' else key).numpy()[:len(rows)]
        out['cluster96_unit']=unit(out['cluster96_unit'])
        return out
    def _pca(self,raw):
        # Match full-width GEMM and truncate before the separate output normalization.
        rich=np.empty((len(raw),192),'f4')
        for lo in range(0,len(raw),256):
            x=np.asarray(raw[lo:lo+256],dtype='f4');n=len(x)
            if n<256:x=np.concatenate([x,np.repeat(x[:1],256-n,axis=0)])
            norms=np.linalg.norm(x,axis=1,keepdims=True);require(np.isfinite(norms).all() and (norms>0).all(),'Invalid source norm')
            normalized=x/np.maximum(norms,np.float32(1e-30));z=(normalized-self.mean)@self.basis;rich[lo:lo+n]=z[:n]
        return unit(rich)
    def project(self,raw,*,input_contract):
        self._input(raw,input_contract);out=self._display(raw);out['retrieval192_unit']=self._pca(raw)
        require(all(np.isfinite(x).all() for x in out.values()),'Nonfinite projection');return out
    def _assign(self,z):
        a=self.cluster;c=self.manifest['cluster'];types={'leaf':'i4','parent':'i4','leaf_confidence':'f8','parent_confidence':'f8','radius':'f8'}
        raw={k:np.empty(len(z),t) for k,t in types.items()}
        for lo in range(0,len(z),128):
            ix,d=assignment.exact_incoming(a['references'],z[lo:lo+128]);v=assignment.vote(ix,d,a['leaf'],a['parent_map'])
            for k,x in v.items():raw[k][lo:lo+len(x)]=x
        policy=assignment.policy(raw,a['parent_map'],c['thresholds'])
        return {**{'raw__'+k:v for k,v in raw.items()},**{'policy__'+k:v for k,v in policy.items()}}
    def project_and_assign(self,raw,*,input_contract,row_ids):
        require(isinstance(row_ids,np.ndarray) and row_ids.dtype==np.int64 and row_ids.shape==(len(raw),),'Caller row IDs must be int64 in request order')
        coordinates=self.project(raw,input_contract=input_contract)
        return {'row_ids':row_ids.copy(),'coordinates':coordinates,'assignments':self._assign(coordinates['cluster96_unit']),'coordinate_identities':dict(self.coordinate_identities),'cluster_identity':self.manifest['cluster']['identity']}
