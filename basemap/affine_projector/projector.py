"""Opt-in fixed bounded affine retrieval; new explicit CPU256 coordinate context.

No display, grouping, fitting, index, query codec, implicit policy switch or GPU fallback.
"""
import hashlib,json,pathlib,zipfile,math
import numpy as np
import torch
import torch.nn.functional as F
import scipy
from threadpoolctl import threadpool_info
from .reference_codec import require,digest,array_identity,encode_references,_ids

SCHEMA='experimental-fixed-bounded-affine192-cpu256-v1'
INPUT='7753f085ca987fa9a1123f848e3c53d527aee367399e7f20a22bc14dc5a1ffc3'
RUNTIME={'numpy':'2.4.4','torch':'2.11.0+cu128','scipy':'1.17.1','torch_threads':4,'interop_threads':1,'BLAS_threads':1,'device':'cpu','autocast':False,'matmul_precision':'highest','padding':256}
BRANCH={'dimension':1536,'hidden':None,'activation':None,'residual_scale':0.05,'residual_radial_denominator':'max(L2(g),1)','residual_scale_basis':'L2(centered_PCA)','source_normalization':'NumPy_FP32_L2_eps1e-30_zero_raw_reject','padding':'normalize_then_zero_to256_then_truncate','PCA_arithmetic':'Torch_CPU_FP32_center_then_full_width_GEMM','residual_arithmetic':'Torch_CPU_FP32_single_F.linear','inference_addition':'where(residual==0,pca,pca+residual)_signed_zero_preserving','output_normalization':'NumPy_FP32_L2_eps1e-30_zero_projection_preserved'}
HERE=pathlib.Path(__file__).resolve().parent
MODEL_PROFILES=json.loads((HERE/'model-profiles.json').read_text())
CODE_FILES=['projector.py','reference_codec.py','__init__.py','runtime-pins.json','model-profiles.json']

def sha(path):
 h=hashlib.sha256()
 with pathlib.Path(path).open('rb') as f:
  for part in iter(lambda:f.read(4*2**20),b''):h.update(part)
 return h.hexdigest()
def runtime():
 require(np.__version__==RUNTIME['numpy'] and str(torch.__version__)==RUNTIME['torch'] and scipy.__version__==RUNTIME['scipy'],'Declared numerical library versions required')
 require(torch.get_num_threads()==4 and torch.get_num_interop_threads()==1 and not torch.cuda.is_initialized(),'Fresh declared CPU thread/device policy required')
 require(torch.get_float32_matmul_precision()=='highest' and not torch.is_autocast_enabled('cpu'),'Highest FP32/no CPU autocast policy required')
 pools=[p for p in threadpool_info() if p['user_api']=='blas'];require(pools and all(p['num_threads']==1 for p in pools),'Exactly one BLAS thread required')
 return pools

def numeric(path,specs):
 require(path.stat().st_size<16*2**20,'Closed small numeric archive required')
 with zipfile.ZipFile(path) as z:
  names=z.namelist();require(len(names)==len(set(names)) and set(names)=={k+'.npy' for k in specs},'Closed numeric member inventory required')
  require(sum(x.file_size for x in z.infolist())<16*2**20,'Uncompressed numeric bound')
  for name,shape in specs.items():
   info=z.getinfo(name+'.npy')
   with z.open(info) as f:
    require(np.lib.format.read_magic(f)==(1,0),'Only NPY1.0 numeric members supported');actual,fortran,dt=np.lib.format.read_array_header_1_0(f,max_header_size=10000)
    require(actual==shape and dt==np.dtype('<f4') and f.tell()+math.prod(shape)*4==info.file_size,'Exact finite FP32 shape/length contract')
 with np.load(path,allow_pickle=False) as z:arrays={k:z[k].copy(order='K') for k in specs}
 require(all(np.isfinite(a).all() for a in arrays.values()),'Nonfinite numeric asset')
 return arrays

def shapes(width):return {'output.weight':(width,1536),'output.bias':(width,)}
def coordinate_identity(m):
 return digest({'input_contract':m['input_contract'],'runtime':m['runtime'],'branch':m['branch'],'model_id':m['model_id'],'files':m['files'],'projector_code_sha256':m['runtime_code']['projector.py'],'output':'retrieval'+str(m['width'])+'_unit','device_context':'new_CPU_padded256_not_an_archived_GPU_identity'})

def verify_preserved_packages():
 pins=json.loads((HERE/'runtime-pins.json').read_text());require(set(pins)=={'unchanged_packages','old_encoded_identities_preserved'} and pins['old_encoded_identities_preserved'] is True,'Closed preservation pins required')
 expected={'composite_lens/composite.py','composite_lens/assignment.py','composite_lens/__init__.py','reference_codec/codec_lens.py','reference_codec/reference_codec.py','reference_codec/runtime-pins.json','reference_codec/__init__.py','residual_projector/projector.py','residual_projector/reference_codec.py','residual_projector/__init__.py','residual_projector/runtime-pins.json','residual_projector/model-profiles.json'}
 require(set(pins['unchanged_packages'])==expected,'Complete original twelve-file inventory required')
 for name,value in pins['unchanged_packages'].items():
  path=HERE.parent/name;require(not path.is_symlink() and path.resolve().is_relative_to(HERE.parent) and sha(path)==value,'Original compatible package file changed')

class BoundedAffineProjector:
 def __init__(self,root,*,manifest_sha256,experimental=False):
  require(experimental is True,'Explicit experimental affine projector opt-in required');runtime();verify_preserved_packages();root=pathlib.Path(root)
  require(root.is_dir() and not root.is_symlink() and {p.name for p in root.iterdir()}=={'manifest.json','residual.npz','pca.npz'},'Closed flat residual bundle required')
  require(all(p.is_file() and not p.is_symlink() for p in root.iterdir()) and (root/'manifest.json').stat().st_size<32768 and sha(root/'manifest.json')==manifest_sha256,'Caller-pinned closed manifest required')
  m=json.loads((root/'manifest.json').read_text());self.manifest=m
  require(set(m)=={'schema','status','default_promotion','model_id','width','input_contract','runtime','branch','runtime_code','files','coordinate_identity','source_provenance'},'Closed manifest schema required')
  require(m['schema']==SCHEMA and m['status']=='EXPERIMENTAL_CPU_CONTEXT_REQUIRES_QUALIFICATION' and m['default_promotion'] is False,'Explicit experimental context required')
  require(m['model_id'] in MODEL_PROFILES and m['input_contract']==INPUT and m['runtime']==RUNTIME and type(m['width']) is int,'Fixed model/input/runtime contract')
  profile=MODEL_PROFILES[m['model_id']];self.width=profile['width'];require(m['width']==self.width and m['branch']==dict(BRANCH,width=self.width),'Fixed branch arithmetic required')
  require(m['runtime_code']=={name:sha(HERE/name) for name in CODE_FILES},'Imported runtime code identity changed')
  require(set(m['files'])=={'residual.npz','pca.npz'} and set(m['source_provenance'])=={'producer_freeze_sha256','saved_audit_sha256','root_acceptance_sha256'},'Closed assets/provenance required')
  require(m['source_provenance']==profile['source_provenance'],'Fixed audited GPU ancestry required; CPU qualification remains separate')
  for name,expected in [('residual.npz',profile['residual_sha256']),('pca.npz',profile['PCA_sha256'])]:
   value=m['files'][name];require(set(value)=={'bytes','sha256'} and type(value['bytes']) is int and value['bytes']==(root/name).stat().st_size and value['sha256']==expected==sha(root/name),'Fixed numeric model identity changed')
  self.coordinate_identity=coordinate_identity(m);require(m['coordinate_identity']==self.coordinate_identity,'Coordinate identity mismatch')
  weights=numeric(root/'residual.npz',shapes(self.width));pca=numeric(root/'pca.npz',{'mean':(1536,),'basis':(1536,self.width)})
  for name in m['files']:require(sha(root/name)==m['files'][name]['sha256'],'Numeric asset changed while reading')
  self._weights={k:torch.from_numpy(v) for k,v in weights.items()};self._mean=torch.from_numpy(pca['mean']);self._basis=torch.from_numpy(pca['basis'])
  self.reference_contract={'role':'reference','coordinate_identity':self.coordinate_identity,'width':self.width,'producer_context':{'kind':'affine192_CPU_padded256','context_identity':digest({'manifest_sha256':manifest_sha256,'runtime':m['runtime'],'runtime_code':m['runtime_code'],'role':'reference'})}}
 @property
 def coordinate_identities(self):return {'retrieval'+str(self.width)+'_unit':self.coordinate_identity}
 def _project(self,raw,contract):
  runtime();require(contract==INPUT,'Original stored embedding contract required')
  require(isinstance(raw,np.ndarray) and raw.dtype==np.dtype('<f4') and raw.ndim==2 and raw.shape[1]==1536 and len(raw)<=4096 and np.isfinite(raw).all(),'Bounded finite stored FP32 rows required')
  require(raw.tobytes()==np.ascontiguousarray(raw.astype('<f2').astype('<f4')).tobytes(),'Only exact stored FP16 decoded to FP32 supported')
  x=np.ascontiguousarray(raw,dtype=np.float32);norm=np.linalg.norm(x,axis=1,keepdims=True);require(np.isfinite(norm).all() and (norm>0).all(),'Nonzero finite source norm required');x=x/np.maximum(norm,np.float32(1e-30));result=np.empty((len(x),self.width),'f4');w=self._weights
  with torch.inference_mode(),torch.autocast(device_type='cpu',enabled=False):
   for lo in range(0,len(x),256):
    count=min(256,len(x)-lo);v=torch.zeros((256,1536),dtype=torch.float32);v[:count]=torch.from_numpy(x[lo:lo+count]);p=(v-self._mean)@self._basis;g=F.linear(v,w['output.weight'],w['output.bias']);r=(torch.linalg.vector_norm(p,dim=1,keepdim=True)*0.05)*(g/torch.linalg.vector_norm(g,dim=1,keepdim=True).clamp_min(1.));z=torch.where(r==0,p,p+r)[:count].numpy();result[lo:lo+count]=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),np.float32(1e-30))
  require(np.isfinite(result).all(),'Nonfinite output');result.flags.writeable=False;return result
 def project_queries(self,raw,*,input_contract):return self._project(raw,input_contract)
 def project_references(self,raw,*,input_contract):return self._project(raw,input_contract)
 def encode_references(self,raw,*,input_contract,row_ids):
  _ids(row_ids,len(raw));coords=self.project_references(raw,input_contract=input_contract)
  return encode_references(coords,row_ids=row_ids,contract=self.reference_contract,expected_source_array_identity=array_identity(coords),expected_row_ids_array_identity=array_identity(row_ids))
