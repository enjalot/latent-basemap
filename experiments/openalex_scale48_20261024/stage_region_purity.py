"""Fresh source-label diagnostic, separate from older panel calibration."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from .region_purity_source import BASE, REG
import sys


def stage():
    datasets = sorted(c['dataset'] for c in read(ROOT/'reports/benchmark-matrix-initial-v1.json')['conditions'])
    assert len(datasets) == 8
    for name in ['region-purity-core-qualification-v1.json', 'region-purity-source-qualification-v1.json']:
        q = read(ROOT/'reports'/name)
        assert q['status'] == 'passed' and bind(q['source']['path']) == q['source']
    immutable(REG, dict(status='registered', datasets=datasets, seed=20261024, query_seed=831,
        codebook_sample_rows=65536, lloyd_iterations=20, vocabularies=[256, 1024], query_count=128,
        vocabulary='One frozen Euclidean codebook per granularity and dataset, fit only to a uniform 65,536-row sample of public train_512k. FP32 input normalization, then FP64 Lloyd assignment and stable CPU reductions. Same labels across every scale and method.',
        metric='Ratio of mean map label agreement to mean source label agreement; both numerators also retained. Exact fractional cutoff-tie credit in FP64 Euclidean neighborhoods, with component-distance boundary refinement. A ratio above one can indicate excess region separation, not better quality.',
        budgets=['B15', 'B250', 'B2000', 'fraction_0.1pct'], fraction_rounding='half-up full reference population; public queries verified disjoint',
        universes='Each dataset: heldout1M and nested training512K/2M/4M. OpenAlex additionally nested projection1M/2M/4M/8M. Union panels remain unmeasured in this initial extension.',
        query_selection='128 uniform public dev queries, same positions per dataset across all universes; no protected roles or map outcomes used for source labels.',
        uncertainty='Paired public identity-family resampling, conditional on these codebooks and 128 queries. No old purity calibration or new selection gate.',
        historical_relation='Restores the label-agreement question with a fresh fixed public label model. It does not reproduce historical vocabularies or approximate memberships.',
        initial_scope='Shared source producers first; map jobs admitted by exact score and coordinate bindings after source completion.',
        source_core=bind(Path(__file__).with_name('region_purity_source.py')),
        metric_core=bind(Path(__file__).with_name('region_purity_core.py')),
        source=bind(Path(__file__)), registered_utc=now()))
    canary = ROOT/'reports/region-purity-cuda-qualification-v1.json'
    jid = 'region-purity-cuda-qualification-v1'
    job(jid, [PYTHON, '-m', MODULE+'.region_purity_cuda_qualification'], gpu=True,
        seconds=300, threads=4, memory=8, disk=.01, outputs=[canary], dependencies=[REG], priority=31)
    validate(read(ROOT/'specs'/(jid+'.job.json')), read(ROOT/'campaign.json'))
    admission = ROOT/'registrations/region-purity-source-admission-v1.json'
    jid = 'region-purity-source-admit-v1'
    job(jid, [PYTHON, '-m', MODULE+'.stage_region_purity', 'admit'], seconds=120, threads=1,
        memory=2, disk=.01, outputs=[admission], dependencies=[canary], priority=32)
    validate(read(ROOT/'specs'/(jid+'.job.json')), read(ROOT/'campaign.json'))


def admit():
    qpath = ROOT/'reports/region-purity-cuda-qualification-v1.json'
    q = read(qpath)
    reg = read(REG)
    assert q['status'] == 'passed'
    assert q['metric_core'] == reg['metric_core'] and q['source_core'] == reg['source_core']
    admission = ROOT/'registrations/region-purity-source-admission-v1.json'
    immutable(admission, dict(status='admitted', registration=bind(REG), qualification=bind(qpath),
        source=bind(Path(__file__)), admitted_utc=now()))
    for dataset in reg['datasets']:
        cp = BASE/dataset/'codebooks/complete.json'
        jid = 'region-purity-codebooks-'+dataset
        job(jid, [PYTHON, '-m', MODULE+'.region_purity_source', 'codebooks', dataset], gpu=True, fit=True,
            seconds=1200, threads=4, memory=12, disk=.05, outputs=[cp], dependencies=[admission], priority=80)
        validate(read(ROOT/'specs'/(jid+'.job.json')), read(ROOT/'campaign.json'))
        for role in ['ref_heldout', 'train_4m']+(['proj_8m'] if dataset == 'openalex-denseon' else []):
            jid = 'region-purity-source-'+dataset+'-'+role
            job(jid, [PYTHON, '-m', MODULE+'.region_purity_source', 'universe', dataset, role], gpu=True,
                seconds=2400, threads=4, memory=12, disk=.1, outputs=[BASE/dataset/role/'complete.json'],
                dependencies=[cp, admission], priority=81)
            validate(read(ROOT/'specs'/(jid+'.job.json')), read(ROOT/'campaign.json'))
    print('Region purity: eight frozen vocabularies and seventeen shared source producers admitted', flush=True)


if __name__ == '__main__':
    {'stage': stage, 'admit': admit}[sys.argv[1]]()
