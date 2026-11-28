"""Admit both canonical singleton bindings and placement binding lists."""
from .region_purity_maps import *
from . import region_purity_maps as original


def coordinate_list(value):
    result = [value] if isinstance(value, dict) else value
    assert isinstance(result, list) and all(isinstance(b, dict) and {'path', 'sha256'} <= set(b) for b in result)
    return result


def sweep():
    fixture = dict(path='/fixture/coordinates.npy', sha256='fixture')
    assert coordinate_list(fixture) == coordinate_list([fixture]) == [fixture]
    proof = ROOT/'reports/region-purity-binding-adapter-v2.json'
    if not proof.exists():
        immutable(proof, dict(status='passed', singleton_and_list_equivalent=True,
            original_map_core=bind(Path(original.__file__)), source=bind(Path(__file__)), completed_utc=now()))
    assert read(proof)['source'] == bind(Path(__file__))
    added = []
    retained = skipped = 0
    for rec in score_records():
        role = reference_role(rec)
        if role is None or rec['query_role'] != 'dev_queries':
            skipped += 1
            continue
        identifier = rec['summary']['sha256'][:24]
        rp = ROOT/'registrations/region-purity-maps'/(identifier+'.json')
        if rp.exists():
            assert read(rp)['score'] == rec['summary']
            retained += 1
            continue
        if 'validation' in rec:
            validation = read(rec['validation']['path'])
            assert validation['status'] == 'passed' and not validation['failures']
            qb = coordinate_list(validation['coordinates']['dev_queries'])
        else:
            score = read(rec['summary']['path'])
            assert score['status'] == 'complete' and score['scalar_ranks_and_top15_passed']
            assert not score['sealed_test_opened']
            qb = coordinate_list(score['query_coordinates'])
        assert rec['query_count'] == 4096 and len(qb) == 1
        for b in qb+rec['reference_coordinates']:
            assert bind(b['path']) == b
        source = BASE/rec['dataset']/role/'complete.json'
        output = ROOT/'reports/region-purity-maps'/(identifier+'.json')
        immutable(rp, dict(status='registered', score=rec['summary'], family=rec['family'],
            dataset=rec['dataset'], model=rec['model'], placement=rec.get('placement'),
            training_support_rows=rec.get('training_support_rows'), reference_fitted_rows=rec.get('reference_fitted_rows'),
            reference_panel=rec['reference_panel'], reference_count=rec['reference_count'],
            reference_role=role, source_agreement=str(source),
            full_query_ids_sha256=rec['query_ids_sha256'], reference_ids_set_sha256=rec['reference_ids_set_sha256'],
            query_coordinates=qb, reference_coordinates=rec['reference_coordinates'],
            score_validation=rec.get('validation'), fit=rec['fit'], output=str(output),
            registration=bind(REG), source=bind(Path(original.__file__)), binding_adapter=bind(proof), registered_utc=now()))
        jid = 'region-purity-map-'+identifier
        job(jid, [PYTHON, '-m', MODULE+'.region_purity_maps', 'run', rp], seconds=600, threads=2,
            memory=6, disk=.005, outputs=[output], dependencies=[source, rp], priority=94)
        validate(read(ROOT/'specs'/(jid+'.job.json')), read(ROOT/'campaign.json'))
        added.append(identifier)
    print(json.dumps(dict(added=len(added), retained=retained, excluded_other_populations=skipped)), flush=True)


if __name__ == '__main__':
    sweep()
