"""Opt-in bounded reference batches: FP32 unit coordinates -> FP16 -> FP32.

This codec is not a projector, query codec, distance engine or assignment API.
Versioned residual CPU256 context; original reference codec module and packets remain unchanged.
Declared producer identity is provenance, not a certificate of quality/context parity.
"""
from dataclasses import dataclass
import hashlib,json,pathlib,os
import numpy as np

SCHEMA='experimental-residual-cpu256-fp16-reference-batch-v1'
MAX_ROWS=4096
MAX_ARTIFACT_BYTES=8*2**20
POLICY={'source_dtype':'<f4','stored_dtype':'<f2','decoded_dtype':'<f4','rounding':'NumPy_IEEE_binary16_round_to_nearest_ties_to_even','renormalize_after_decode':False,'zero_projection':'preserve_zero_and_signed_zero','role':'reference_only','normalization_admission':'FP32_unit_with_abs_norm_tolerance_2e-6_or_exact_zero','query_policy':'unchanged_FP32_not_encoded'}

def require(ok,message):
    if not ok:raise ValueError(message)
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def array_identity(a):return digest({'dtype':a.dtype.str,'shape':list(a.shape),'bytes_sha256':hashlib.sha256(a.tobytes(order='C')).hexdigest()})
def _hash(value):return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)
def _ids(value,rows):
    require(isinstance(value,np.ndarray) and value.dtype==np.dtype('<i8') and value.shape==(rows,),'Row IDs must be ordered int64; duplicates are retained')
def _contract(contract):
    require(type(contract) is dict and set(contract)=={'coordinate_identity','width','producer_context','role'},'Closed reference coordinate contract required')
    require(contract['role']=='reference','Only reference coordinates may be encoded')
    require(_hash(contract['coordinate_identity']) and type(contract['width']) is int and contract['width'] in [96,192],'Explicit coordinate identity/width required')
    ctx=contract['producer_context']
    require(type(ctx) is dict and set(ctx)=={'kind','context_identity'},'Closed producer context required')
    require(ctx['kind']=='residual_CPU_padded256' and _hash(ctx['context_identity']),'Explicit CPU/GPU reference context required')
    return json.loads(json.dumps(contract))
def _readonly(a,dtype):
    value=np.array(a,dtype=dtype,copy=True,order='C');value.flags.writeable=False;return value

@dataclass(frozen=True)
class EncodedReferences:
    codes: np.ndarray
    row_ids: np.ndarray
    metadata: dict
    @property
    def encoded_identity(self):return self.metadata['encoded_identity']


def encode_references(coordinates,*,row_ids,contract,expected_source_array_identity,expected_row_ids_array_identity):
    """Encode an explicitly bound reference coordinate batch; never normalize it."""
    contract=_contract(contract);require(np.little_endian,'This version requires a little-endian host')
    require(isinstance(coordinates,np.ndarray) and coordinates.dtype==np.dtype('<f4') and coordinates.ndim==2 and coordinates.shape[1]==contract['width'] and len(coordinates)<=MAX_ROWS,'Finite bounded FP32 reference matrix required')
    _ids(row_ids,len(coordinates));require(_hash(expected_source_array_identity) and _hash(expected_row_ids_array_identity) and array_identity(coordinates)==expected_source_array_identity and array_identity(row_ids)==expected_row_ids_array_identity,'Caller-pinned source-coordinate or row-ID array changed');require(np.isfinite(coordinates).all(),'Nonfinite reference coordinate')
    norms=np.linalg.norm(coordinates,axis=1)
    require(np.isfinite(norms).all() and np.all((np.abs(norms-1)<2e-6)|np.all(coordinates==0,axis=1)),'References must already be unit-or-zero; codec does not normalize')
    codes=_readonly(coordinates,'<f2');require(np.isfinite(codes).all(),'FP16 overflow or nonfinite code')
    ids=_readonly(row_ids,'<i8')
    metadata=dict(schema=SCHEMA,policy=dict(POLICY),contract=contract,rows=len(codes),numpy_version=np.__version__,codec_implementation_sha256=sha(__file__),source_coordinates_array_identity=array_identity(coordinates),row_ids_array_identity=array_identity(ids),codes_array_identity=array_identity(codes),coordinate_payload_bytes=codes.nbytes,decoded_transient_coordinate_bytes=len(codes)*contract['width']*4)
    metadata['encoded_identity']=digest(metadata)
    return EncodedReferences(codes,ids,metadata)

def validate(packet,*,expected_encoded_identity,expected_coordinate_identity):
    require(isinstance(packet,EncodedReferences),'Typed reference batch required');m=packet.metadata
    require(type(m) is dict and set(m)=={'schema','policy','contract','rows','numpy_version','codec_implementation_sha256','source_coordinates_array_identity','row_ids_array_identity','codes_array_identity','coordinate_payload_bytes','decoded_transient_coordinate_bytes','encoded_identity'},'Closed reference batch metadata required')
    contract=_contract(m['contract']);require(_hash(expected_encoded_identity) and _hash(expected_coordinate_identity),'Caller-pinned coordinate and encoded identities required')
    require(m['encoded_identity']==expected_encoded_identity==digest({k:v for k,v in m.items() if k!='encoded_identity'}),'Encoded reference identity changed')
    require(contract['coordinate_identity']==expected_coordinate_identity and m['schema']==SCHEMA and m['policy']==POLICY and m['numpy_version']==np.__version__ and m['codec_implementation_sha256']==sha(__file__),'Reference codec/context contract changed')
    require(_hash(m['source_coordinates_array_identity']) and type(m['rows']) is int and 0<=m['rows']<=MAX_ROWS,'Invalid source identity or row count')
    a=packet.codes;require(isinstance(a,np.ndarray) and a.dtype==np.dtype('<f2') and a.shape==(m['rows'],contract['width']) and a.flags.c_contiguous and np.isfinite(a).all(),'Invalid stored FP16 code matrix');_ids(packet.row_ids,m['rows'])
    require(array_identity(a)==m['codes_array_identity'] and array_identity(packet.row_ids)==m['row_ids_array_identity'],'Stored rows/codes changed')
    require(m['coordinate_payload_bytes']==a.nbytes and m['decoded_transient_coordinate_bytes']==a.size*4,'Payload/transient accounting changed')
    return contract

def decode_references(packet,*,expected_encoded_identity,expected_coordinate_identity):
    validate(packet,expected_encoded_identity=expected_encoded_identity,expected_coordinate_identity=expected_coordinate_identity)
    return {'coordinates':_readonly(packet.codes,'<f4'),'row_ids':_readonly(packet.row_ids,'<i8'),'source_coordinate_identity':expected_coordinate_identity,'encoded_identity':expected_encoded_identity,'role':'reference_only','renormalized':False}

def save_references(packet,root,*,expected_encoded_identity,expected_coordinate_identity):
    """Write one bounded batch to a new directory; no full index construction."""
    validate(packet,expected_encoded_identity=expected_encoded_identity,expected_coordinate_identity=expected_coordinate_identity)
    root=pathlib.Path(root);require(not root.exists() and not root.is_symlink() and root.parent.is_dir(),'A new batch directory under an existing parent is required');root.mkdir()
    for name,array in [('codes.npy',packet.codes),('row_ids.npy',packet.row_ids)]:
        with (root/name).open('xb') as f:np.save(f,array,allow_pickle=False);f.flush();os.fsync(f.fileno())
    files={name:{'bytes':(root/name).stat().st_size,'sha256':sha(root/name)} for name in ['codes.npy','row_ids.npy']}
    manifest={'schema':SCHEMA,'packet':packet.metadata,'files':files,'no_index_or_search_structure':True}
    data=(json.dumps(manifest,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();require(sum(v['bytes'] for v in files.values())+len(data)<MAX_ARTIFACT_BYTES,'Batch artifact bound')
    with (root/'codec.json').open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    return {'path':str(root/'codec.json'),'sha256':sha(root/'codec.json'),'encoded_identity':expected_encoded_identity,'total_bytes':sum(v['bytes'] for v in files.values())+len(data)}

def load_references(root,*,manifest_sha256,expected_encoded_identity,expected_coordinate_identity):
    """Load only a caller-pinned closed batch; validate headers before allocation."""
    root=pathlib.Path(root);require(root.is_dir() and not root.is_symlink() and {p.name for p in root.iterdir()}=={'codec.json','codes.npy','row_ids.npy'},'Closed flat batch directory required')
    for p in root.iterdir():require(p.is_file() and not p.is_symlink(),'Flat regular assets required')
    require((root/'codec.json').stat().st_size<32768 and _hash(manifest_sha256) and sha(root/'codec.json')==manifest_sha256,'Caller-pinned codec manifest changed')
    m=json.loads((root/'codec.json').read_text());require(set(m)=={'schema','packet','files','no_index_or_search_structure'} and m['schema']==SCHEMA and m['no_index_or_search_structure'] is True and set(m['files'])=={'codes.npy','row_ids.npy'},'Closed stored-batch schema')
    meta=m['packet'];contract=_contract(meta['contract']);rows=meta['rows'];require(type(rows) is int and 0<=rows<=MAX_ROWS,'Bounded batch row count')
    arrays={}
    require(sum(p.stat().st_size for p in root.iterdir())<MAX_ARTIFACT_BYTES,'Stored batch bound')
    for name,shape,dtype in [('codes.npy',(rows,contract['width']),np.dtype('<f2')),('row_ids.npy',(rows,),np.dtype('<i8'))]:
        path=root/name;spec=m['files'][name];require(set(spec)=={'bytes','sha256'} and type(spec['bytes']) is int and spec['bytes']==path.stat().st_size and sha(path)==spec['sha256'],'Stored asset hash/size changed')
        with path.open('rb') as f:
            require(np.lib.format.read_magic(f)==(1,0),'Only closed NPY1.0 arrays supported')
            got_shape,fortran,got_dtype=np.lib.format.read_array_header_1_0(f,max_header_size=10000)
            require(got_shape==shape and got_dtype==dtype and not fortran,'Stored array header changed')
            require(f.tell()+int(np.prod(shape))*dtype.itemsize==path.stat().st_size,'Exact payload length required')
        arrays[name]=_readonly(np.load(path,allow_pickle=False),dtype)
    packet=EncodedReferences(arrays['codes.npy'],arrays['row_ids.npy'],meta)
    validate(packet,expected_encoded_identity=expected_encoded_identity,expected_coordinate_identity=expected_coordinate_identity);return packet
