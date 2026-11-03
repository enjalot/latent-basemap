"""Bounded CPU-only numerical/performance comparison; scientific maps stay fixed."""
from datetime import datetime,timezone
import hashlib,json,os,resource,shutil,sys,time
from pathlib import Path
import numpy as np
C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S=C/'placement-throughput-v1';CODE=C/'placement-throughput-code-v1'
INTENT=C/'placement-throughput-intent-v1/intent.json'
PARENT_CODE=C/'affine-partial-tsne-code-v1'
ORDER=[4,8,8,4]
sys.path.insert(0,str(PARENT_CODE))
import partial_core as pc
import importlib.util
cap_path=C/'nce-kernel-noise-training-code-v1/totalcap.py'
spec=importlib.util.spec_from_file_location('throughput_qualified_cap',cap_path)
cap=importlib.util.module_from_spec(spec);spec.loader.exec_module(cap)

def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def write(p,j):
 p=Path(p);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(j,indent=2,allow_nan=False)+'\n');t.replace(p)
def guard():
 assert os.environ['CUDA_VISIBLE_DEVICES']==''
 assert time.time()<min(1792282227,read(S/'window.json')['deadline_timestamp'])
 assert shutil.disk_usage(C).free>=150*2**30
 assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=12*2**30
 assert int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024>=16*2**30

def qualify(inputs=False):
 plan,ex=read(S/'contract.json'),read(S/'execution.json')
 assert sha(S/'contract.json')==ex['contract_sha256']
 assert sha(CODE/'manifest.json')==ex['manifest_sha256']
 for directory,h in {str(CODE):ex['manifest_sha256'],**plan['dependencies']}.items():
  folder=Path(directory);assert sha(folder/'manifest.json')==h
  for fn,v in read(folder/'manifest.json').items():assert sha(folder/fn)==v
 if inputs:
  for p,h in plan['input_sha256'].items():guard();assert sha(p)==h,p
 return plan

def exported(points,shift,center,scale,d):
 native=np.load(pc.paths(d)['direct300K'],mmap_mode='r')
 result=np.empty((2005000,d),np.float32)
 for start in range(0,len(result),32768):
  guard();end=min(start+32768,len(result))
  proposal=((np.asarray(points[start:end])+shift)/scale+center).astype(np.float32)
  result[start:end],_=cap.totalcap(native[start:end],proposal)
 assert np.isfinite(result).all()
 return result
