"""Public constructor, portable pins and serialized codec semantics; synthetic only."""
import json
import pathlib
import struct
import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits
from basemap.composite_lens import composite as api
from basemap.reference_codec import ReferenceCodecLens
from basemap.reference_codec import reference_codec as codec

def synthetic_bundle(root):
 network={k:np.zeros(s,'f4') for k,s in api.shapes().items()};network['retrieval.bias'][0]=1.;network['display2.bias'][:]=[.5,-.5];network['display3.bias'][:]=[.25,.5,-.25]
 pca={'mean':np.zeros(1536,'f4'),'basis':np.eye(1536,192,dtype='f4')};refs=np.zeros((10000,96),'f4');refs[:,0]=1
 clusters={'references':refs,'positions':np.arange(10000,dtype='i8'),'leaf':np.zeros(10000,'i4'),'parent_map':np.zeros(1,'i4')}
 for name,arrays in [('network.npz',network),('pca.npz',pca),('cluster96.npz',clusters)]:np.savez(root/name,**arrays)
 files={name:{'bytes':(root/name).stat().st_size,'sha256':api.sha(root/name)} for name in ['network.npz','pca.npz','cluster96.npz']}
 m=dict(schema=api.SCHEMA,status='EXPERIMENTAL_UNQUALIFIED_EXPORT',default_promotion=False,feature_contract={'assignment':'cluster96_unit','retrieval':'retrieval192_unit','display':['display2','display3']},input_contract=api.INPUT,runtime=api.runtime_for(1),runtime_code={name:api.sha(pathlib.Path(api.__file__).parent/name) for name in ['composite.py','assignment.py']},branches={'network':{**api.NETWORK,'weights':'network.npz'},'pca':{**api.PCA,'weights':'pca.npz'}},files=files)
 m['coordinate_identities']=api.identities(m);cluster=dict(arrays_sha256=files['cluster96.npz']['sha256'],projection_identity=m['coordinate_identities']['cluster96_unit'],projection='cluster96_unit',assignment_batch=128,neighbors=5,tie_order='original_fit_position',thresholds={name:{'confidence':0.,'radius':100.} for name in ['leaf80','leaf50','parent80']});cluster['identity']=api.digest(cluster);m['cluster']=cluster;(root/'manifest.json').write_text(json.dumps(m));return api.sha(root/'manifest.json')

@pytest.fixture
def bundle(tmp_path):
    torch.set_num_threads(4)
    # Tests in a dedicated process; preserve a caller's already configured value.
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1, user_api='blas'):
        yield tmp_path, synthetic_bundle(tmp_path)


def test_public_wrapper_and_serialized_roundtrip(bundle, tmp_path):
    root, manifest_hash = bundle
    base = api.CompositeLens(root, manifest_sha256=manifest_hash)
    lens = ReferenceCodecLens(root, manifest_sha256=manifest_hash, experimental=True)
    raw = (np.arange(3*1536, dtype='f4').reshape(3,1536)%19/16).astype('f2').astype('f4')
    ids = np.array([9, 2, 9], 'i8')
    left = base.project_and_assign(raw, input_contract=api.INPUT, row_ids=ids)
    right = lens.project_and_assign(raw, input_contract=api.INPUT, row_ids=ids)
    for group in ['coordinates', 'assignments']:
        assert set(left[group]) == set(right[group])
        for name in left[group]:
            assert left[group][name].tobytes() == right[group][name].tobytes()
            assert left[group][name].dtype == right[group][name].dtype
    assert left['coordinate_identities'] == right['coordinate_identities']
    assert left['cluster_identity'] == right['cluster_identity']
    packet = lens.encode_references(raw, input_contract=api.INPUT, row_ids=ids)
    expected = b''.join(struct.pack('<e', float(v)) for v in left['coordinates']['retrieval192_unit'].ravel())
    assert packet.codes.tobytes() == expected
    pin = codec.save_references(packet, root/'batch', expected_encoded_identity=packet.encoded_identity, expected_coordinate_identity=lens.coordinate_identities['retrieval192_unit'])
    saved = codec.load_references(root/'batch', manifest_sha256=pin['sha256'], expected_encoded_identity=packet.encoded_identity, expected_coordinate_identity=lens.coordinate_identities['retrieval192_unit'])
    decoded = codec.decode_references(saved, expected_encoded_identity=packet.encoded_identity, expected_coordinate_identity=lens.coordinate_identities['retrieval192_unit'])
    assert decoded['coordinates'].tobytes() == np.frombuffer(expected,'<f2').astype('<f4').tobytes()
    assert np.array_equal(decoded['row_ids'], ids)
    assert decoded['coordinates'].nbytes == 3*192*4
    assert packet.codes.nbytes == 3*192*2


def test_opt_in_and_pin_tampering_fail_before_assets(bundle, monkeypatch):
    root, manifest_hash = bundle
    with pytest.raises(ValueError, match='opt-in'):
        ReferenceCodecLens(root, manifest_sha256=manifest_hash)
    from basemap.reference_codec import codec_lens
    original_read = pathlib.Path.read_text
    def changed(path, *args, **kw):
        value = original_read(path, *args, **kw)
        if path.name == 'runtime-pins.json':
            data = json.loads(value)
            data['unchanged_runtime_files']['composite.py']['sha256'] = '0'*64
            return json.dumps(data)
        return value
    monkeypatch.setattr(pathlib.Path, 'read_text', changed)
    with pytest.raises(ValueError, match='runtime changed'):
        ReferenceCodecLens(root, manifest_sha256=manifest_hash, experimental=True)


@pytest.mark.parametrize('width', [96,192])
def test_half_bits_role_and_archive_corruption(width, tmp_path):
    x = np.zeros((3,width), '<f4'); x[:,0] = [1., -0., -1.]
    ids = np.array([5,5,1],'<i8')
    contract = dict(role='reference', coordinate_identity='a'*64, width=width,
                    producer_context=dict(kind='declared_GPU_reference256', context_identity='b'*64))
    kwargs = dict(row_ids=ids, contract=contract, expected_source_array_identity=codec.array_identity(x), expected_row_ids_array_identity=codec.array_identity(ids))
    packet = codec.encode_references(x, **kwargs)
    assert packet.codes.tobytes() == b''.join(struct.pack('<e',float(v)) for v in x.ravel())
    with pytest.raises(ValueError, match='reference'):
        codec.encode_references(x, **{**kwargs,'contract':{**contract,'role':'query'}})
    target = tmp_path/'batch'
    pin = codec.save_references(packet, target, expected_encoded_identity=packet.encoded_identity, expected_coordinate_identity='a'*64)
    payload = bytearray((target/'codes.npy').read_bytes()); payload[-1] ^= 1
    (target/'codes.npy').write_bytes(payload)
    with pytest.raises(ValueError):
        codec.load_references(target, manifest_sha256=pin['sha256'], expected_encoded_identity=packet.encoded_identity, expected_coordinate_identity='a'*64)
