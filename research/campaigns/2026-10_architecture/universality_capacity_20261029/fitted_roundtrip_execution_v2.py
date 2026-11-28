"""H32 bounded scoring adapter repair; no target or coordinate regeneration."""
from .common import *
from . import fitted_roundtrip as science
from experiments.benchmark_20261019.truth import array_sha256
import numpy as np
import sys,time

REG=ROOT/'registrations/hierarchy-fitted-roundtrip-evaluation-v2.json'
QUAL=ROOT/'reports/hierarchy-fitted-roundtrip-evaluation-qualification-v2.json'
ENROLLED=ROOT/'audits/hierarchy-fitted-roundtrip-evaluation-enrollment-v2.json'
EXPERIMENT='UC-B2-H32-fitted-roundtrip-evaluation-v2'
teacher,affine,METHODS=science.teacher,science.affine,science.METHODS
original_directory=science.directory


def directory(ds):
    path=ROOT/'hierarchy'/ds/'fitted-roundtrip-evaluation-v2'
    path.mkdir(parents=True,exist_ok=True)
    return path


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    for inp in r['reuse_inputs'].values():
        for b in inp.values():checked(b)
    checked(r['scientific_registration'])
    return science.registry()


def unresolved(out,name,reason):
    immutable(out/name,dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason=reason,completed_utc=now()))


def qualify():
    start=time.monotonic();r=registry();results=[]
    for ds in ('openalex','monet'):
        out=original_directory(ds);p=read(out/'projection.json');role=np.load(checked(p['roster']))
        state=np.load(checked(r['inputs'][ds]['state']));tr=read(checked(p['truth_manifest']))
        for name,raw in (('query',role['query_ids']),('reference',state['training_ids'])):
            canonical=np.asarray(raw,np.int64)
            assert raw.dtype==np.uint32 and np.array_equal(canonical.astype(raw.dtype),raw)
            assert tr[name+'_ids_sha256']==array_sha256(canonical)
            if name=='reference':assert tr['reference_ids_set_sha256']==array_sha256(np.sort(canonical))
            results.append(dict(dataset=ds,role=name,rows=len(raw),original_dtype=str(raw.dtype),canonical_dtype=str(canonical.dtype),
                exact_integer_values_and_order=True,truth_identity_exact_after_canonicalization=True))
        assert not list(out.glob('d[23]_*.json'))
        assert read(out/'projection-attempt.json')['scientific_status']=='complete'
    immutable(QUAL,dict(status='passed',registration=bind(REG),checks=results,
        scope='Lossless ID canonicalization only; exact targets, roster and placement bytes reused. No scientific outcome or GPU replay.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def score(ds):
    from . import fitted_roundtrip_evaluate_v2 as evaluation
    registry();out=directory(ds)
    if not QUAL.exists() or read(QUAL)['status']!='passed':unresolved(out,'score-attempt.json','ID adapter qualification did not pass');return
    evaluation.score(ds)


def compare(ds):
    from . import fitted_roundtrip_evaluate_v2 as evaluation
    registry();directory(ds);evaluation.compare(ds)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
