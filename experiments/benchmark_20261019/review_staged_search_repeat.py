"""Manager admission of a bounded public CAGRA repeatability diagnostic."""
import argparse
from pathlib import Path
from unittest.mock import patch

from .publish_first_test_gate import binding, read, sha, write


def review(job_path,output):
    from . import diagnose_staged_projection_search_repeats as diagnostic
    job=read(job_path)
    assert sha(job_path)=='c780fb34107818a5339e31a237f84a4547d9271b595c4ab48805a97928de7fb0'
    assert job['argv'][:3]==['/data/latent-basemap/cuml-env/bin/python','-m','experiments.benchmark_20261019.diagnose_staged_projection_search_repeats']
    assert job['gpu'] and not job['is_fit'] and not job['env']
    assert (job['threads'],job['memory_gib'],job['disk_gib'],job['seconds'])==(4,12,1,600)
    sp=Path(job['argv'][3]);spec=read(sp)
    assert sha(sp)=='08885946058c349a41dc6af4c13f2577cbae65458497d6acd93368ca2242bd51'
    assert sha(diagnostic.__file__)==spec['qualifier_sha256']=='234d1a47958f8f5eed0a02867e406c5ad6873dd5bc4833c196538bc9816dcba0'
    preflight=diagnostic.preflight(sp)
    assert preflight['status']=='passed'
    class BeforeGPU(Exception):pass
    def stop():raise BeforeGPU()
    with patch('basemap.run_controller.require_active_lease',stop):
        try:diagnostic.qualify(sp)
        except BeforeGPU:pass
        else:raise AssertionError('did not stop at GPU boundary')
    assert not Path(spec['output_dir']).exists()
    write(output,{'schema':'manager-staged-search-repeat-admission-v1','status':'admitted','failures':[],
                  'job':binding(job_path),'diagnostic':binding(diagnostic.__file__),'preflight':preflight,
                  'actual_consumer_metadata_before_gpu':'passed','reviewer':binding(__file__),
                  'scope':'128 public dev rows, one index, four ABBA searches, raw candidates and final outputs saved; no production qualification or test access.'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('job','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();assert not a.output.exists();review(a.job,a.output)
