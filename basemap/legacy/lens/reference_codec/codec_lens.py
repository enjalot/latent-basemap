"""Separate opt-in wrapper; canonical CompositeLens files and identities unchanged."""
import pathlib,json,hashlib
from ..composite_lens import CompositeLens
from .. import composite_lens as composite_package
from ..composite_lens import assignment
from ..composite_lens import composite as original
from .reference_codec import encode_references,require,digest,array_identity,_ids

class ReferenceCodecLens:
    def __init__(self,root,*,manifest_sha256,experimental=False):
        require(experimental is True,'Explicit experimental reference-codec opt-in required')
        pins=json.loads((pathlib.Path(__file__).parent/'runtime-pins.json').read_text())
        require(set(pins)=={'unchanged_runtime_files','canonical_runtime_edited'} and pins['canonical_runtime_edited'] is False,'Closed runtime pins required')
        modules={'composite.py':original,'assignment.py':assignment,'__init__.py':composite_package}
        require(set(pins['unchanged_runtime_files'])==set(modules),'Complete original runtime pins required')
        package_root=pathlib.Path(composite_package.__file__).resolve().parent
        for name,module in modules.items():
            binding=pins['unchanged_runtime_files'][name]
            require(set(binding)=={'sha256'},'Portable hash-only runtime pin required')
            path=pathlib.Path(module.__file__).resolve()
            require(path==package_root/name,'Imported runtime is outside its canonical package')
            require(hashlib.sha256(path.read_bytes()).hexdigest()==binding['sha256'],'Pinned original runtime changed')
        self._base=CompositeLens(root,manifest_sha256=manifest_sha256)
        require(self._base.blas==1,'This wrapper prospectively fixes one BLAS and four Torch threads')
        self.reference_contract={'role':'reference','coordinate_identity':self._base.coordinate_identities['retrieval192_unit'],'width':192,'producer_context':{'kind':'composite_CPU_padded256','context_identity':digest({'manifest_sha256':manifest_sha256,'runtime':self._base.manifest['runtime'],'runtime_code':self._base.manifest['runtime_code'],'branch':self._base.manifest['branches']['pca'],'role':'reference'})}}
    @property
    def coordinate_identities(self):return dict(self._base.coordinate_identities)
    def project(self,raw,*,input_contract):
        """Unchanged FP32 query/display/group outputs; no query quantization."""
        return self._base.project(raw,input_contract=input_contract)
    def project_and_assign(self,raw,*,input_contract,row_ids):
        return self._base.project_and_assign(raw,input_contract=input_contract,row_ids=row_ids)
    def encode_references(self,raw,*,input_contract,row_ids):
        # One original public projection. No source normalization shared or changed.
        _ids(row_ids,len(raw))
        values=self._base.project(raw,input_contract=input_contract)
        return encode_references(values['retrieval192_unit'],row_ids=row_ids,contract=self.reference_contract,expected_source_array_identity=array_identity(values['retrieval192_unit']),expected_row_ids_array_identity=array_identity(row_ids))
