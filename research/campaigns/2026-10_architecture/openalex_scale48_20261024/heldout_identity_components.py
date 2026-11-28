"""Reconstruct public heldout identity groups from global identity metadata only."""
from .common import *
from experiments.benchmark_20261019.data_rowwise import identity_components
import numpy as np
import time


OUT=ROOT/'data/public-heldout-identity/complete.json'


def run():
    started=time.monotonic()
    # A selected pair connected only through an unselected bridge must join.
    ids=np.arange(5,dtype=np.uint64);family=np.array([b'a',b'a',b'b',b'c',b'd'],dtype='V1')
    vectors=np.array([b'u',b'v',b'v',b'w',b'x'],dtype='V1')
    fixture=identity_components(ids,{'family':family},vectors)
    assert fixture[[0,2]].tolist()==[0,0] and fixture[3]!=fixture[4]
    manifest=next(x['role_manifest'] for x in read(ROOT/'reports/benchmark-matrix-initial-v1.json')['conditions'] if x['dataset']=='openalex-denseon')
    mp=Path(manifest['path']);assert bind(mp)==manifest;m=read(mp);audit=m['identity_audit']
    sidecars={b['path']:b['sha256'] for b in audit['sidecars']}
    requested=dict(stable_row_ids=m['source']['row_id_path'],exact_vector_digest=audit['exact_vector_digests']['path'])
    requested.update({key:b['path'] for key,b in audit['family_ids'].items()})
    arrays={};bindings={}
    for key,path in requested.items():
        binding=bind(path);assert binding['sha256']==sidecars[path];bindings[key]=binding
        arrays[key]=np.load(path,mmap_mode='r',allow_pickle=False)
    n=m['source']['shape'][0];assert all(a.shape==(n,) for a in arrays.values())
    components=identity_components(arrays['stable_row_ids'],{k:arrays[k] for k in audit['family_ids']},arrays['exact_vector_digest'])
    def rolepath(field,role):
        path=Path(m[field][role]);return path if path.is_absolute() else mp.parent/path
    devrows=rolepath('role_arrays','dev_queries');devgroups=rolepath('role_identity_component_arrays','dev_queries')
    assert sha(devrows)==m['role_array_sha256']['dev_queries']
    assert sha(devgroups)==m['role_identity_component_sha256']['dev_queries']
    np.testing.assert_array_equal(components[np.load(devrows)],np.load(devgroups))
    refrows=rolepath('role_arrays','ref_heldout');refids=rolepath('role_id_arrays','ref_heldout')
    assert sha(refrows)==m['role_array_sha256']['ref_heldout'] and sha(refids)==m['role_id_sha256']['ref_heldout']
    selected=np.load(refrows);np.testing.assert_array_equal(arrays['stable_row_ids'][selected],np.load(refids))
    values=np.asarray(components[selected],np.uint64);assert len(values)==1000000
    expected=m['selection_receipt']['rowwise_sampling']['component_owner_counts']['ref_heldout']
    assert len(np.unique(values))==expected
    out=OUT.parent;out.mkdir(parents=True,exist_ok=True);path=out/'ref_heldout.identity_components.u64.npy'
    assert not path.exists();np.save(path,values)
    write(OUT,dict(status='complete',groups=bind(path),reference_rows=bind(refrows),reference_ids=bind(refids),
        role_manifest=manifest,global_identity_metadata=bindings,global_metadata_rows=n,
        reference_component_count=expected,registered_owner_count_replayed=True,
        existing_dev_groups=bind(devgroups),dev_all4096_components_replayed_bitwise=True,
        transitive_unselected_bridge_fixture_passed=True,global_closure_used=True,
        source_vectors_read=False,protected_role_arrays_read=False,model_coordinates_or_outcomes_read=False,
        numerical_core=bind(REPO/'experiments/benchmark_20261019/data_rowwise.py'),
        source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    print('PUBLIC HELDOUT IDENTITY GROUPS',expected,'dev replay passed',time.monotonic()-started,flush=True)


if __name__=='__main__':run()
