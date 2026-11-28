"""Admit sensitivity fits after the ineffective-seed audit."""
from .common import *
from .jobs import enqueue,spec
from . import perturbed_reference_core as core
import numpy as np


def main():
    audit=ROOT/'reports/actual4m-seed-effect-audit-v1.json'
    result=read(audit);assert result['status']=='complete' and not result['seeds_change_output']
    from experiments.openalex_scale48_20261024 import reference_core
    priorqual=PRIOR/'reports/reference-core-qualification-v1.json'
    q=read(priorqual);assert q['status']=='passed' and q['core']==bind(reference_core.__file__)
    # The inherited optimizer is the same function object, including its exact
    # graph filtering and query exclusion; only its initial values change.
    assert core.cold_layout is reference_core.cold_layout
    assert core.filter_references is reference_core.filter_references
    assert core.query_anchors is reference_core.query_anchors
    x=np.random.default_rng(42).normal(size=(128,2))
    np.testing.assert_array_equal(core.perturb(x,43,0),x)
    np.testing.assert_array_equal(core.perturb(x,43),core.perturb(x,43))
    assert not np.array_equal(core.perturb(x,43),core.perturb(x,44))
    np.testing.assert_array_equal(x,np.random.default_rng(42).normal(size=(128,2)))
    qual=ROOT/'reports/reference-initialization-qualification-v1.json'
    immutable(qual,dict(status='passed',core=bind(core.__file__),original_qualification=bind(priorqual),
        original_core=bind(reference_core.__file__),source=bind(__file__),
        unchanged_optimizer_function=True,unchanged_reference_filter=True,unchanged_query_exclusion=True,
        zero_perturbation_identity=True,deterministic_seed_effect=True,input_unmodified=True))
    basepath=PRIOR/'data/support-reference-transfer/support4m-reference4m-direct512/cold-registration.json'
    base=read(basepath)
    for seed in [43,44]:
        name=f'actual4m4m-initnoise001-s{seed}'
        value=dict(base,seed=seed,workers=8,names={'cold1000':name},
            parent_registration=bind(basepath),qualification=bind(qual),source=bind(__file__),
            status='registered',initialization_noise_fraction=.01,
            treatment='Independent Gaussian initialization noise with per-axis SD1% of source initialization SD; optimizer, graph, coarse teacher, partition and query exclusion fixed.',
            scope='Conditional robustness to local initial conditions on the actual4M-support/4M-reference map. Not independent neural-teacher or hierarchy seeds.',
            seed_audit=bind(audit),zero_noise_control=bind(PRIOR/'fits/support4m-reference4m-direct512-cold1000-s42/fit.json'),
            evaluation='Identical independent query placement and unchanged exact scoring; report each run, paired query uncertainty and run-to-run range. Do not label two noisy fits as an estimate of all pipeline randomness.',
            registered_utc=now())
        path=ROOT/'registrations'/(name+'.json');immutable(path,value)
        enqueue(spec(name,MODULE+'.reference_replication',[path,'cold1000'],
            threads=8,memory=12,seconds=9000,disk=1,fit=True,python=TSNE_PYTHON,
            outputs=[ROOT/'fits'/name/'fit.json']),dependencies=[{**bind(path),'status':'registered'},{**bind(qual),'status':'passed'}])
    print('Registered two actual4M-map initialization sensitivity fits.')


if __name__=='__main__':main()
