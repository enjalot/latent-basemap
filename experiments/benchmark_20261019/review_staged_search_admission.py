"""Manager preflight of the public DINO same-index cache qualification job."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from .publish_first_test_gate import binding, read, sha, write


def review(path, output):
    from . import qualify_staged_projection_search as qualifier
    from . import staged_projection_search as consumer
    from . import projection_search
    job = read(path)
    assert job['argv'][:3] == ['/data/latent-basemap/cuml-env/bin/python', '-m',
                             'experiments.benchmark_20261019.qualify_staged_projection_search']
    assert len(job['argv']) == 4 and job['environment_role'] == 'graph'
    assert (job['threads'], job['memory_gib'], job['disk_gib'], job['seconds']) == (4,12,.5,600)
    assert job['gpu'] is True and job['is_fit'] is False and not job.get('env')
    spec_path = Path(job['argv'][3]); spec = read(spec_path)
    assert sha(projection_search.__file__) == 'b1445c3fbc489717dfaab62972ce2d1accefd1d74378ff8c723581415fca75aa'
    assert sha(qualifier.__file__) == spec['qualifier_sha256'] == '97e799b0a055383e90247ee3286b065d5f016de7dfa3f605e24a3ebdfd21be9d'
    assert sha(consumer.__file__) == spec['stage_adapter_sha256'] == 'a6bb2eca8a5fe33d2e2468288106cd648820b125c549f4dfce71e7370845145b'
    assert job['expected_outputs'] == [str(Path(spec['output_dir'])/'qualification.json')]
    preflight = qualifier.preflight(spec_path)
    assert preflight['status'] == 'passed'
    class BeforeGPU(Exception): pass
    def stop(): raise BeforeGPU()
    with patch('basemap.run_controller.require_active_lease', stop):
        try: qualifier.qualify(spec_path)
        except BeforeGPU: pass
        else: raise AssertionError('Actual qualifier did not reach the GPU boundary')
    assert not Path(spec['output_dir']).exists()
    result = {'schema':'benchmark-manager-staged-search-qualification-admission-v1',
              'status':'admitted', 'failures':[], 'job':binding(path), 'spec':binding(spec_path),
              'preflight':preflight, 'actual_qualifier_metadata_before_gpu':'passed',
              'consumer':binding(consumer.__file__), 'qualifier':binding(qualifier.__file__),
              'frozen_projection_search':binding(projection_search.__file__),
              'reviewer':binding(__file__), 'test_role_values_read':False,
              'scope':'Same-index original vs cached vectors, exact original128-row query batches; all4096dev and128witnesses per other public role. Production search still requires successful qualification review.'}
    write(output,result)
    print(json.dumps({'status':'admitted','output':binding(output)}))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert not a.output.exists()
    review(a.job,a.output)
