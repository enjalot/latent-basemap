"""Original M3 calibration-defined cohorts, frozen before candidate scoring."""
from pathlib import Path
import sys
import time
import traceback
from .durable_common import bind, checked, read, write
from .owner_m3_final_projection_v1 import completed


def inverse_cdf(values, probabilities, np):
    values = np.sort(np.asarray(values, np.float64))
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Finite nonempty calibration values required')
    return values[np.maximum(0, np.ceil(len(values)*np.asarray(probabilities)).astype(np.int64)-1)]


def fit_tree(calibration, np):
    nodes = {}
    def split(positions, node, depth):
        if depth == 4:
            return
        if not len(positions):
            nodes[str(node)] = dict(count=0, axis=None, cut=None)
            split(positions, node*2+1, depth+1)
            split(positions, node*2+2, depth+1)
            return
        iqrs = [float(inverse_cdf(calibration[positions, j], [.75], np)[0]-
                      inverse_cdf(calibration[positions, j], [.25], np)[0]) for j in range(3)]
        axis = int(np.argmax(iqrs))
        cut = float(inverse_cdf(calibration[positions, axis], [.5], np)[0])
        left = calibration[positions, axis] < cut
        nodes[str(node)] = dict(count=len(positions), axis=axis, cut=cut, IQR=iqrs)
        split(positions[left], node*2+1, depth+1)
        split(positions[~left], node*2+2, depth+1)
    split(np.arange(len(calibration)), 0, 0)
    return dict(nodes=nodes, depth=4, leaf_nodes=list(range(15, 31)),
        rule='Largest empirical-inverse-CDF IQR, lowest-axis tie; empirical median; values equal to cut go right. Empty branches remain empty and do not acquire invented cuts.',
        unsupported_rule='A record reaching an empty calibration node has undefined deeper region (-1); it remains in all/source cohorts and is counted explicitly as unsupported.')


def route(tree, coordinates, np):
    labels = np.zeros(len(coordinates), np.int16)
    for depth in range(4):
        previous = labels.copy()
        for node in range(2**depth-1, 2**(depth+1)-1):
            mask = previous == node
            if not mask.any():
                continue
            definition = tree['nodes'][str(node)]
            if definition['axis'] is None:
                labels[mask] = -1
            else:
                labels[mask] = 2*node+1+(coordinates[mask, definition['axis']] >= definition['cut'])
    return labels


def build(spec, out, np):
    from .owner_r4_profiles_v1 import unbundle
    from .owner_r4_assets_v1 import save_array
    from .architecture_truth_v1 import complete_truth_identity
    from experiments.benchmark_20261019.truth import array_sha256
    data, source_binding = completed(**spec['evaluation_source'])
    placement, placement_binding = completed(**spec['F0_projection'])
    f0 = placement['records'][spec['dataset']+'-F0']
    if f0['evaluation_source'] != source_binding:
        raise ValueError('F0 and source population differ')
    cal = np.load(checked(f0['coordinates']['calibration']), allow_pickle=False)
    if cal.shape != (8192, 3):
        raise ValueError('Original8192 F0 calibration required')
    tree = fit_tree(cal, np)
    features = {}
    truth_bindings = {}
    for role in ('calibration', 'dev', 'fitted_A'):
        qi = np.load(checked(data['roles'][role]['ids']), allow_pickle=False)
        qf = np.load(checked(data['roles'][role]['families']), allow_pickle=False)
        values = {}
        for reference in ('reference_clean', 'train_A_1000000'):
            result, result_binding = completed(**spec['truth'][role][reference])
            truth = unbundle(result['truth'])
            if (result['query_role'] != role or result['reference_role'] != reference
                    or result['queries'] != len(qi)
                    or truth['complete_truth_identity'] != complete_truth_identity(truth)
                    or truth['query_ids_sha256'] != array_sha256(qi)
                    or truth['query_families_sha256'] != array_sha256(qf)):
                raise ValueError('Original full source-truth join differs')
            truth_bindings[role+'-'+reference] = result_binding
            if reference == 'reference_clean':
                values['density'] = truth['source_top15_mean_squared_distance'].copy()
            else:
                # Source truth is explicitly ordered(distance, stableID), with
                # every strict and boundary tie. Its first distance is exact.
                values['support'] = truth['source_distances_squared'][truth['offsets'][:-1]].copy()
        features[role] = values
    cuts = {key:inverse_cdf(features['calibration'][key], [.2, .4, .6, .8], np)
            for key in ('density', 'support')}
    roles, occupancy = {}, {}
    for role in data['roles']:
        coordinates = np.load(checked(f0['coordinates'][role]), allow_pickle=False)
        regions = route(tree, coordinates, np)
        arrays = dict(region=regions)
        if role in features:
            arrays.update(features[role])
            for key in ('density', 'support'):
                arrays[key+'_bin'] = np.searchsorted(cuts[key], arrays[key], side='right').astype(np.int8)
        folder = out/'retained'/role
        folder.mkdir()
        roles[role] = dict(arrays={k:save_array(folder/(k+'.npy'), v) for k,v in arrays.items()},
                           ids=data['roles'][role]['ids'], families=data['roles'][role]['families'],
                           rows=data['roles'][role]['rows'])
        occupancy[role] = dict(region_counts=[int(np.count_nonzero(regions == i)) for i in range(15, 31)],
                               undefined_region_count=int(np.count_nonzero(regions == -1)))
    return dict(dataset=spec['dataset'], evaluation_source=source_binding,
        F0_projection=placement_binding, F0_model=f0['model'],
        calibration_coordinates=f0['coordinates']['calibration'], tree=tree,
        cuts={k:v.tolist() for k,v in cuts.items()}, roles=roles, occupancy=occupancy,
        source_truth=truth_bindings, cohorts=27,
        scope='All+5source-density+5nearest-legal-training-support+16fixed F0 regions. Cuts use original8192 calibration only, before candidate scoring. Complete1M sources; exact family/self exclusions. Empty bins remain explicit; unsupported regions are not imputed. No cohort utility selection or uncertainty claim.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    start = time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        np, torch, guard = environment(spec)
        result = build(spec, out, np)
        write(out/'result.json', dict(status='complete', result=result,
                                      elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
                                      scientific_rejection=False, elapsed_seconds=time.monotonic()-start))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
