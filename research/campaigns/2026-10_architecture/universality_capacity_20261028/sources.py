"""Guarded selector reads and byte-verified frozen PCA without disk gathers."""
from .common import *
import numpy as np
import mmap


class Source:
    def __init__(self,ds):
        assert ds in ['openalex','monet'];self.ds=ds
        self.role_path=ROOT/'data'/ds/'roles.json';self.roles=read(self.role_path)
        assert self.roles['status']=='complete' and self.roles['confirmation_status']=='sealed_metadata_only'
        self.manifest=read(checked(self.roles['source_manifest']));self.bound_roles={}
        self.verified_rows=0;self.pca_seconds=0.;self.read_seconds=0.
        self.source_bindings={}
        if ds=='openalex':
            from experiments.benchmark_20261019.truth_roles import _open_verified_source_store
            self.store,self.binding,_=_open_verified_source_store(checked(self.roles['source_manifest']),self.manifest['source'])
            self.source_bindings['source']=self.binding
        else:
            from experiments.benchmark_20261019.source_store import open_verified_store
            full=BENCH/'datasets/monet-dino-full/roles-paired-assignment-rowwise-v3/manifest.json'
            self.store=open_verified_store(read(full)['source']);self.source_bindings['full_manifest']=bind(full)
            receipt=BENCH/'datasets/monet-dino-pca768/identity/pca-vector-digest-receipt.json';self.pca_receipt=read(receipt)
            self.source_bindings['pca_receipt']=bind(receipt);r=self.pca_receipt
            model=np.load(checked(dict(path=r['pca_transform']['model_path'],sha256=r['pca_transform']['model_sha256'])))
            self.mean=np.ascontiguousarray(model['mean'],dtype=np.float32)
            self.components=np.ascontiguousarray(model['components'],dtype=np.float32)
            assert hashlib.sha256(self.mean.tobytes()).hexdigest()==r['pca_transform']['mean_sha256']
            assert hashlib.sha256(self.components.tobytes()).hexdigest()==r['pca_transform']['components_sha256']
            digest_path=checked(dict(path=r['digests']['path'],sha256=r['digests']['sha256']))
            self.expected=np.load(digest_path,mmap_mode='r')
        self.shape=(self.manifest['source']['shape'][0],768)

    def role(self,name,count=None):
        if name=='confirmation_sealed' or name not in self.roles['records']:
            raise ValueError('Unapproved/closed numerical role: '+name)
        if name not in self.bound_roles:
            r=self.roles['records'][name]
            self.bound_roles[name]=(np.load(checked(r['selector']),mmap_mode='r'),np.load(checked(r['ids']),mmap_mode='r'))
        rows,ids=self.bound_roles[name]
        count=len(rows) if count is None else int(count);assert 0<count<=len(rows)
        return Role(self,name,rows[:count],ids[:count])

    def raw_rows(self,rows):
        """Caller receives only authorized role rows via Role; never a whole source."""
        import time
        rows=np.asarray(rows,dtype=np.int64);assert rows.ndim==1
        t=time.monotonic();raw=self.store.read_rows(rows,dtype=np.float32);self.read_seconds+=time.monotonic()-t
        if self.ds=='openalex':return raw.astype(np.float16)
        # Maintain the historical GEMM M=20000 shape. Exact per-row digest
        # validation, not an assumed arithmetic equivalence, is the gate.
        from threadpoolctl import threadpool_limits
        result=np.empty((len(rows),768),np.float16);t=time.monotonic()
        with threadpool_limits(limits=4):
            for begin in range(0,len(rows),20000):
                end=min(begin+20000,len(rows));m=end-begin
                padded=np.zeros((20000,1536),np.float32);padded[:m]=raw[begin:end]
                y=(padded-self.mean)@self.components;y/=np.linalg.norm(y,axis=1,keepdims=True)+np.float32(1e-12)
                values=np.ascontiguousarray(y[:m].astype(np.float16))
                hashes=np.array([np.void(hashlib.blake2b(memoryview(v).cast('B'),digest_size=16).digest()) for v in values],dtype='V16')
                bad=np.flatnonzero(hashes!=self.expected[rows[begin:end]])
                if len(bad):raise ValueError(f'FrozenPCA byte mismatch: {len(bad)}/{m}; first global row {rows[begin+bad[0]]}. No changed representation is admitted.')
                result[begin:end]=values;self.verified_rows+=m
        self.pca_seconds+=time.monotonic()-t
        return result

    def close(self):self.store.close()


class Role:
    ndim=2
    dtype=np.dtype('float32')
    def __init__(self,source,name,rows,ids):
        self.source,self.name,self.rows,self.ids=source,name,rows,ids
        self.shape=(len(rows),768)
    def __len__(self):return len(self.rows)
    def __getitem__(self,key):
        selected=np.atleast_1d(self.rows[key]);x=self.source.raw_rows(selected).astype(np.float32)
        norms=np.linalg.norm(x,axis=1,keepdims=True)
        assert np.isfinite(norms).all() and np.all(norms>0)
        return x/norms
    def materialize(self,dtype=np.float32):
        """RAM only, sorted physical reads and scattering to the frozen role order."""
        values=np.empty(self.shape,dtype=dtype);order=np.argsort(self.rows,kind='stable')
        for begin in range(0,len(order),20000):
            pos=order[begin:begin+20000];values[pos]=self[pos]
        return values
