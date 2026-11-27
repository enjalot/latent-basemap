"""Prospective native3D disk reservation from the completed matched-size fit."""
from .common import *
from .jobs import enqueue
from .scheduler_v3 import admission_lock, alive


def register():
    old_id = '10-fit-openalex-A4000000-w1024-d3-s42'
    new_id = old_id+'-storage-v2'
    reg = ROOT/'registrations/operations-native3D-storage-v2.json'
    reference_path = SECONDARY/'fits/monet-A4000000-w1024-d3-s42/fit.json'
    reference = read(reference_path)
    science_path = ROOT/'registrations/fits-v1.json'
    science = read(science_path)
    cell = next(c for c in science['cells'] if c['id'] == 'openalex-A4000000-w1024-d3-s42')
    assert reference['status'] == 'complete' and reference['successful_updates'] == 650874
    assert reference['actual_n'] == cell['n'] == 4000000
    assert reference['parameter_count'] == cell['parameter_count']
    monet_edges = read(checked(reference['cell']['fuzzy']))['edge_count']
    alex_edges = read(checked(cell['fuzzy']))['edge_count']
    assert alex_edges < monet_edges
    # Same number of nodes, parameters, update/curve horizon and observation
    # tensors. The only large edge-count-dependent resume array is the loader
    # permutation. Use the larger MONET checkpoint without subtracting its
    # extra edges, and add8MiB per checkpoint for metadata variation.
    full_state = reference['latest_resume_checkpoint']['bytes']
    terms = dict(two_rolling_states=2*(full_state+8*1024**2),
                 worst_case_four_int64_exposure_arrays=int(4*4000000*8*1.01)+1024**2,
                 three_inference_exports=3*16*1024**2,
                 seven_curve_outputs_and_receipts=16*1024**2,
                 additional_headroom=96*1024**2)
    forecast = sum(terms.values())
    assert forecast < 2.3*GIB
    with admission_lock(ROOT):
        assert not (ROOT/'jobs'/old_id/'receipt.json').exists()
        state_path = ROOT/'jobs'/old_id/'state.json'
        if state_path.exists():
            s = read(state_path)
            assert not (s.get('status') == 'running' and
                        (alive(s.get('controller', {})) or alive(s.get('child', {}))))
        item = read(ROOT/'queue'/(old_id+'.json'))
        old = read(checked(item['spec']))
        immutable(reg, dict(status='registered', experiment_id='UC-B2-native3D-storage-v2',
            created_utc=now(), source=bind(__file__), scientific_registration=bind(science_path),
            reference_fit=bind(reference_path), predecessor_spec=item['spec'],
            reference_full_state_bytes=full_state, reference_edge_count=monet_edges,
            candidate_edge_count=alex_edges, conservative_peak_terms_bytes=terms,
            forecast_peak_bytes=forecast, reservation_gib=2.3,
            evidence='The original observer retires all but the newest full checkpoint before writing another: at most two full states. The completed equal-node/equal-width/equal-dimension/equal-horizon MONET state has more graph edges. Use its complete serialized size without subtracting the extra loader permutation bytes; add metadata, worst-case exposure/export/curve space and96MiB headroom.',
            source_retention_policy=bind(REPO/'experiments/universality_capacity_20261028/observed_training.py'),
            unchanged='Original scientific argv, identities, initialization, graph,650874update horizon,6600second runtime, RAM/CPU/GPU bounds, gates and expected outputs. Only the unstarted disk reservation changes from2.5to2.3GiB.',
            stopping='The global physical6GiB ceiling and60GiB volume floors still apply; no optimistic materialization credit. A storage failure is operational and remains unresolved scientifically.'))
        os.replace(ROOT/'queue'/(old_id+'.json'), ROOT/'retired-queue'/(old_id+'.json'))
        successor = dict(old, id=new_id, disk_gib=2.3, disk_by_volume_gib={'/data':2.3},
                         registration=bind(reg), experiment_id='UC-B2-native3D-storage-v2',
                         source_bindings=[*old['source_bindings'], bind(__file__)])
        enqueue(successor, item['dependencies'])
        replaced = []
        for p in sorted((ROOT/'queue').glob('*.json')):
            dep = read(p)
            if not any(d.get('path') == str(ROOT/'jobs'/old_id/'receipt.json') for d in dep['dependencies']):
                continue
            child = read(checked(dep['spec']))
            assert not (ROOT/'jobs'/child['id']/'receipt.json').exists()
            os.replace(p, ROOT/'retired-queue'/p.name)
            child_new = dict(child, id=child['id']+'-storage-v2')
            dependencies = [dict(d, path=str(ROOT/'jobs'/new_id/'receipt.json'))
                            if d.get('path') == str(ROOT/'jobs'/old_id/'receipt.json') else d for d in dep['dependencies']]
            enqueue(child_new, dependencies); replaced.append(dict(old=child['id'], new=child_new['id']))
        immutable(ROOT/'audits/native3D-storage-v2-enrollment.json',
                  dict(status='complete', created_utc=now(), registration=bind(reg), successor=new_id,
                       dependencies_replaced=replaced))
    print(json.dumps(dict(successor=new_id, forecast_gib=forecast/GIB, reservation_gib=2.3), indent=2))


if __name__ == '__main__':
    register()
