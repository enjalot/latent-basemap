"""Pass canonical neural-environment FP32 inputs to cuVS through RAM only."""
from .common import *
import mmap,subprocess,sys
import numpy as np


def prepare(ds,count):
    fd=os.memfd_create('universality-canonical-input',flags=0)
    os.ftruncate(fd,int(count)*768*4)
    try:
        p=subprocess.run([PYTHON,'-m',MODULE+'.coverage_input','worker',ds,str(count),str(fd)],cwd=REPO,pass_fds=(fd,),capture_output=True,text=True,check=True)
        receipt=json.loads(p.stdout)
        region=mmap.mmap(fd,int(count)*768*4)
        array=np.ndarray((int(count),768),dtype=np.float32,buffer=region)
        assert hashlib.sha256(memoryview(array).cast('B')).hexdigest()==receipt['normalized_input_sha256']
        return array,region,receipt
    finally:os.close(fd)


def worker(ds,count,fd):
    from .coverage import selected_role
    import time,importlib.metadata
    t=time.monotonic();count=int(count);fd=int(fd);s,role,selection=selected_role(ds);assert len(role)==count
    region=mmap.mmap(fd,count*768*4);array=np.ndarray((count,768),dtype=np.float32,buffer=region)
    order=np.argsort(role.rows,kind='stable')
    for start in range(0,count,20000):
        pos=order[start:start+20000];array[pos]=role[pos]
    digest=hashlib.sha256(memoryview(array).cast('B')).hexdigest()
    v=dict(status='complete',dataset=ds,role=role.name,rows=count,role_manifest=bind(s.role_path),
        source=bind(__file__),reader=bind(REPO/'experiments/universality_capacity_20261028/sources.py'),executable=sys.executable,
        numpy_version=importlib.metadata.version('numpy'),normalized_input_sha256=digest,
        source_bindings=s.source_bindings,pca_verified_rows=s.verified_rows,elapsed_seconds=time.monotonic()-t,
        storage='anonymoussharedmemfd;RAMonly;nosourcediskcopy',completed_utc=now())
    s.close();print(json.dumps(v))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
