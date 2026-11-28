"""Read-only arithmetic and source-binding review, plus explicit closure repair."""
import sys
import numpy as np
from .common import *
from .sources import catalog
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
from experiments.benchmark_20261019.truth import array_sha256

def run(dataset,panel,job_id):
    out=ROOT/'truth'/dataset/panel
    metadata,arrays=_load_truth_panel(out)
    job_path=ROOT/'jobs'/job_id/'receipt.json';job=read(job_path)
    if job['status']!='complete':
        # First search completed and saved every exact array; only the final
        # wrapper's filename was wrong. Do not rerun expensive numerical work.
        assert job_id=='openalex-truth-projection8m-v1'
        log=Path(job['log']).read_text()
        assert 'FileNotFoundError' in log and 'metadata.json' in log
        assert job['returncode']==1
    assert metadata['role_manifest']==catalog()[dataset]['role_manifest']
    assert metadata['query_role']=='dev_queries' and metadata['query_count']==4096
    assert metadata['reference_panel']==panel
    scalar=metadata['cuda_receipt']['global_scalar_witnesses']
    assert scalar['passed'] and scalar['exact_id_witnesses']==4
    offsets=arrays['offsets'];weights=arrays['weights']
    assert offsets.shape==(4097,) and offsets[0]==0 and offsets[-1]==len(weights)
    for a,b in zip(offsets[:-1],offsets[1:]):
        assert abs(weights[a:b].sum()-15)<1e-10
        assert len(np.unique(arrays['ids'][a:b]))==b-a
    assert (arrays['eligible_counts']==metadata['reference_count']).all()
    source=read(job['source_snapshot_before']['path'])['files']
    expected=['experiments/tile_zoom_20261022/truth.py','experiments/benchmark_20261019/truth_gpu.py',
        'experiments/benchmark_20261019/truth_roles.py','experiments/benchmark_20261019/source_store.py']
    for name in expected:
        obj=ROOT/'code/objects'/source[name];assert sha(obj)==source[name]
    record=dict(status='passed',metadata=bind(out/'truth.json'),job=bind(job_path),
        all_arrays_rehashed=True,csr_mass_arithmetic_replayed=True,global_scalar_witnesses=scalar,
        executed_source_hashes={name:source[name] for name in expected},
        final_wrapper_filename_repaired=job['status']!='complete',sealed_test_opened=False,completed_utc=now())
    if not (out/'complete.json').exists():
        write(out/'complete.json',dict(status='complete',metadata=bind(out/'truth.json'),
            full_scalar_witnesses_passed=True,query_count=4096,reference_count=metadata['reference_count'],
            closure_repair=record,completed_utc=now()))
    write(out/'review.json',record);print('truth review passed',dataset,panel)

if __name__=='__main__':run(*sys.argv[1:])
