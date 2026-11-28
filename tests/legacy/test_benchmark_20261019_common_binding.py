import json
from pathlib import Path
import pytest
from experiments.benchmark_20261019 import bind_matrix_artifacts as binder


@pytest.mark.parametrize('dataset', ['openalex-denseon', 'jina-fineweb-en'])
def test_every_dataset_binds_both_neural_dimensions_to_shared_horizon(tmp_path, monkeypatch, dataset):
    rung = tmp_path/'2m'; (rung/'specs').mkdir(parents=True)
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'source': {'shape':[24260000,768], 'dtype':'<f2'}}))
    plan = dict(manifest_id='m', role_manifest_sha256='s', role_manifest_path=str(manifest),
                rungs={'2m':{'methods':{'N2':{},'N3':{}}}})
    for method in ('N2','N3'):
        (rung/'specs'/f'{method}.json').write_text(json.dumps(dict(seed=42,edges_path='/edges.npz',
            edges_receipt_path='/edges.json',inputs={'source_vector_store':'/large.npy'})))
    monkeypatch.setattr(binder,'_verify_stage',lambda *args:(plan,rung))
    monkeypatch.setattr(binder,'_verify_gather_graph',lambda *args:({}, {}, None, tmp_path/'graph.json','gather','graph'))
    monkeypatch.setattr(binder,'_verify_fuzzy',lambda *args:({'edge_count':48832140},tmp_path/'fuzzy.json','fuzzy'))
    monkeypatch.setattr(binder,'_resolve_successful_search',lambda *args:({},tmp_path/'search.json','search'))
    monkeypatch.setattr(binder,'_verify_search_panel',lambda *args:None)
    monkeypatch.setattr(binder,'prepare_scheduler_spec',lambda role,**kw:dict(
        environment_role=role,script=str(kw['script']),memory_gib=kw['memory_gib'],seconds=kw['seconds']))
    result=binder.bind_after_search(tmp_path,dataset,'2m')
    assert result['status']=='bound_after_search'
    assert result['method_horizons']=={'N2':323102,'N3':323102}
    assert len(result['ready_jobs'])==2
    for path in result['ready_jobs']:
        job=json.loads(Path(path).read_text())
        assert job['environment_role']=='parametric_torch'
        assert job['script'].endswith('/parametric_fit.py')
        assert job['memory_gib']==56


def test_old_native_template_cannot_be_reinterpreted_as_common_recipe():
    with pytest.raises(ValueError,match='restage'):
        binder._require_common_neural_spec(dict(updates=15000,model_seed=20261014))


def test_large_direct_corpus_memory_allowance_depends_on_input_layout():
    manifest={'source':{'shape':[24260000,768],'dtype':'<f2'}}
    assert binder._neural_host_memory({'inputs':{'source_vector_store':'/matrix.npy'}},manifest,'512k')==56
    assert binder._neural_host_memory({'inputs':{'source_vector_store_manifest':{}}},manifest,'512k')==12
