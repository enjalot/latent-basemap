"""Manager preflight of the public DINO same-index cache qualification job."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from .publish_first_test_gate import binding, read, sha, write


def review(path, output):
    from . import qualify_staged_projection_search_v2 as qualifier
    from . import staged_projection_search_v2 as consumer
    from . import projection_search
    job = read(path)
    assert job['argv'][:3] == ['/data/latent-basemap/cuml-env/bin/python', '-m',
                             'experiments.benchmark_20261019.qualify_staged_projection_search_v2']
    assert len(job['argv']) == 4 and job['environment_role'] == 'graph'
    assert (job['threads'], job['memory_gib'], job['disk_gib'], job['seconds']) == (4,12,.5,600)
    assert job['gpu'] is True and job['is_fit'] is False and not job.get('env')
    spec_path = Path(job['argv'][3]); spec = read(spec_path)
    assert sha(projection_search.__file__) == 'b1445c3fbc489717dfaab62972ce2d1accefd1d74378ff8c723581415fca75aa'
    assert sha(qualifier.__file__) == spec['qualifier_sha256'] == '3010cb4b674256090a2f21ed52d8244c1caaf11d1ac844cd33672dcf681cf963'
    assert sha(consumer.__file__) == spec['stage_adapter_sha256'] == '8e16061fac4b6e6f78ce975083e0e83f6312d0fceb7ead0748ad6ebd43bad483'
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
    result = {'schema':'benchmark-manager-staged-search-qualification-admission-v2',
              'status':'admitted', 'failures':[], 'job':binding(path), 'spec':binding(spec_path),
              'preflight':preflight, 'actual_qualifier_metadata_before_gpu':'passed',
              'consumer':binding(consumer.__file__), 'qualifier':binding(qualifier.__file__),
              'frozen_projection_search':binding(projection_search.__file__),
              'reviewer':binding(__file__), 'test_role_values_read':False,
              'abba_diagnostic':binding(spec['abba_diagnostic_path']),
              'scope':'Same-index original vs cached vectors, exact original128-row query batches; all4096dev and128witnesses per other public role. Normalized input and final15 neighbor/similarity bytes are acceptance criteria; raw candidate ordering/set differences are diagnostic only. Production search still requires successful qualification review.'}
    write(output,result)
    print(json.dumps({'status':'admitted','output':binding(output)}))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert not a.output.exists()
    review(a.job,a.output)
