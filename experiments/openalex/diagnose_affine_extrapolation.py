"""Read-only geometry diagnosis of the completed fixed50 affine transfer."""
import sys
from pathlib import Path
sys.path.insert(0, '/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-transfer-code-v1')
from affine_transfer_common import *
from threadpoolctl import threadpool_limits


def run():
    qualify(); guard(rss_gib=4)
    out = STUDY/'geometry-diagnostic-v1'
    if (out/'complete.json').exists():
        raise FileExistsError('Preserve geometry diagnosis')
    base = np.load(DIRECT)
    path = STUDY/'maps/ridge010/coordinates.f32.npy'
    checked(path, read(path.parent/'complete.json')['coordinate_sha256'])
    points = np.load(path)
    movement = np.linalg.norm(points.astype(np.float64)-base, axis=1)
    rows = np.argsort(movement)[-20:][::-1]
    ids = np.load(SEARCH/'nearest.u32.npy', mmap_mode='r')[rows]
    sim = np.load(SEARCH/'cosine.f32.npy', mmap_mode='r')[rows].astype(np.float64)
    weights = np.exp((sim-sim.max(axis=1, keepdims=True))/.05)
    weights /= weights.sum(axis=1, keepdims=True)
    native, delta = geometry()
    positions, changes = native[ids], delta[ids]
    center = np.einsum('nk,nkd->nd', weights, positions)
    dcenter = np.einsum('nk,nkd->nd', weights, changes)
    sigma = np.sqrt(np.einsum('nk,nkd,nkd->n', weights, changes-dcenter[:, None], changes-dcenter[:, None]))
    row_data = []
    for j, i in enumerate(rows):
        row_data.append({'evaluation_index':int(i),'role':'reference' if i<2000000 else 'development_query',
            'direct':base[i].tolist(),'affine':points[i].tolist(),'movement':float(movement[i]),
            'weighted_anchor_center':center[j].tolist(),'weighted_average_anchor_movement':dcenter[j].tolist(),
            'weighted_RMS_centered_anchor_movement':float(sigma[j]),
            'nearest_control_map_distance':float(np.linalg.norm(positions[j]-base[i],axis=1).min()),
            'source_cosine_min_max':[float(sim[j].min()),float(sim[j].max())]})
    guard(rss_gib=4)
    write_json(out/'complete.json', {'status':'complete','completed_utc':now(),
        'input_sha256':{str(p):sha256(p) for p in [DIRECT,path,NATIVE,SNAPSHOT/'anchors.f64.npy',
            PRIOR/'initialization.f64.npy',SEARCH/'nearest.u32.npy',SEARCH/'cosine.f32.npy',STUDY/'summary.json']},
        'worker_sha256':sha256(Path(__file__)), 'rows':len(base),
        'movement_quantiles_50_90_99_999_max':np.quantile(movement,[.5,.9,.99,.999,1]).tolist(),
        'count_above':{str(k):int(np.sum(movement>k)) for k in [5,10,20]},
        'direct_extent':[base.min(axis=0).tolist(),base.max(axis=0).tolist()],
        'affine_extent':[points.min(axis=0).tolist(),points.max(axis=0).tolist()],
        'top20':row_data,
        'interpretation':'Rare off-support linear extrapolation despite aggregate quality-screen success. A separate bounded-linear test is warranted before deployment.',
        'quality_scores_computed':False,'original_results_modified':False,'GPU_used':False,'final_test_queries_used':False})


if __name__=='__main__':
    with threadpool_limits(limits=4):
        run()
