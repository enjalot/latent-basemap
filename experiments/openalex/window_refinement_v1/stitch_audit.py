"""Independent minimum reduction for owners and all-row saved alignment/composition."""
from window_common import *


def audit_stitch(d,plan,check):
    folder=STUDY/f'fits/{d}d';receipt=read(folder/'complete.json')
    native=np.asarray(np.load(paths(d)['native']),dtype=np.float64)
    windows=np.load(COVERAGE/f'windows-{d}d.u32.npy')
    centers=np.load(COVERAGE/f'centers-{d}d.f64.npy')
    n=len(native);m=windows.shape[1]
    squared=np.empty(windows.shape,dtype=np.float64)
    for k,ids in enumerate(windows):
        delta=native[ids]-centers[k];squared[k]=np.einsum('ij,ij->i',delta,delta)
    minima=np.full(n,np.inf)
    np.minimum.at(minima,windows.ravel(),squared.ravel())
    expected=np.full(n,32767,dtype=np.int16)
    # Unlike the fitting loop, first reduce every distance, then reduce center IDs.
    for k,ids in enumerate(windows):
        equals=squared[k]==minima[ids];np.minimum.at(expected,ids[equals],k)
    expected[expected==32767]=-1
    owner=np.load(folder/'owner.i16.npy');np.testing.assert_array_equal(expected,owner)
    stored=np.load(folder/'stitched.f64.npy');reconstructed=native.copy()
    maximum_transform_error=0.
    for k,ids in enumerate(windows):
        check();path=folder/'windows'/f'c{k:03d}'
        checked(path/'complete.json',receipt['window_receipts'][str(k)])
        window_record=read(path/'complete.json')
        assert window_record['epochs']==200 and window_record['center_id']==k and window_record['dimension']==d
        assert window_record['contract_sha256']==sha256(STUDY/'contract.json')
        graph=GRAPH/'graphs'/f'{d}d-c{k:03d}'
        checked(graph/'complete.json',window_record['graph_receipt_sha256'])
        for name,digest in window_record['files'].items():checked(path/name,digest)
        if window_record['preflight_fit_reused']:
            assert k in [0,64]
            checked(PREFLIGHT/f'{d}d-c{k:03d}'/'complete.json',window_record['preflight_receipt_sha256'])
        local=np.load(path/'local.f32.npy').astype(np.float64)
        aligned=np.load(path/'aligned.f64.npy')
        transform=window_record['alignment'];rotation=np.asarray(transform['rotation']);offset=np.asarray(transform['offset'])
        recomputed=transform['scale']*local@rotation+offset
        np.testing.assert_allclose(aligned,recomputed,atol=2e-10,rtol=0)
        np.testing.assert_allclose(rotation.T@rotation,np.eye(d),atol=2e-12,rtol=0)
        assert transform['scale']>0 and np.isfinite(local).all() and np.isfinite(aligned).all()
        maximum_transform_error=max(maximum_transform_error,float(abs(aligned-recomputed).max()))
        chosen=owner[ids]==k
        assert chosen.sum()==window_record['assigned_rows']
        reconstructed[ids[chosen]]=aligned[chosen]
    np.testing.assert_array_equal(reconstructed,stored)
    np.testing.assert_array_equal(stored[owner<0],native[owner<0])
    assert np.count_nonzero(owner>=0)==receipt['covered_anchors']
    return {'status':'passed','all2M_owners_match_independent_minimum_reductions':True,
        'all128_window_artifact_bindings_checked':True,
        'all_assigned_stitched_coordinates_bit_exact':True,'uncovered_native_coordinates_bit_exact':True,
        'maximum_similarity_transform_error':maximum_transform_error,'covered_anchors':int(np.count_nonzero(owner>=0))}
