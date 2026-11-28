"""Correct the copied Wikipedia review's sole runner-directory lookup."""
from .common import *
from . import review_wiki_partial as original
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import ast
import inspect
import sys

QUAL=ROOT/'reports/wiki-partial-runner-review-qualification-v2.json'
REG=ROOT/'registrations/wiki-partial-runner-review-admission-v2.json'
REVIEW=ROOT/'benchmarks/minilm-wikipedia-en/4m/N2/review.json'
ARCHIVE=ROOT/'failed-partials/wiki-N2-review-original-runner-path-v1.json'
OLD='bench4m-minilm-wikipedia-en-N2-review-after-forecast-v3'
COST='benchmark-fit-cost-minilm-wikipedia-en-N2'
CANONICAL_REVIEW=REPO/'experiments/benchmark_20261019/review_parametric_fit.py'
FREEZE=BENCH/'registrations/evaluation-freeze-v1.json'


def adapted():
    # __file__ is consulted exactly once by this frozen audit, for the adjacent
    # canonical runner path. Every audit check and all other globals are retained.
    return injected(original.audit,__file__=str(CANONICAL_REVIEW))


def runner_check(function,freeze,binding):
    sources={v['path']:v['sha256'] for v in freeze['recipe_sources']}
    path=str(Path(function.__globals__['__file__']).with_name('parametric_fit.py').resolve())
    return sources.get(path)==binding['runner_source_sha256']


def successor(identifier,submit=job):
    item=read(ROOT/'queue'/(identifier+'.json'));spec=read(item['job']['path']);argv=spec['argv'].copy()
    if identifier==OLD:
        assert argv[:3]==[PYTHON,'-m',MODULE+'.review_wiki_partial']
        argv[2]=MODULE+'.review_wiki_partial_runner_v2';suffix='-runner-v2'
    else:
        assert identifier==COST and argv[2]==MODULE+'.benchmark_cost_scaling';suffix='-review-v2'
    submit(identifier+suffix,argv,gpu=spec['gpu'],fit=spec['is_fit'],seconds=spec['seconds'],threads=spec['threads'],
        memory=spec['memory_gib'],disk=spec['disk_gib'],outputs=spec['expected_outputs'],
        dependencies=[*item['dependencies'],QUAL,REG],priority=item['priority'],env=spec['env'])


def qualify():
    failed=read(REVIEW);assert failed['status']=='failed' and failed['failures']==['fit runner differs from registered recipe']
    fit=read(failed['fit_receipt']['path']);binding=fit['binding'];execution=read(failed['job_receipt']['path'])
    for bound in [failed['fit_receipt'],failed['job_receipt'],failed['frozen_evaluation']]:assert bind(bound['path'])==bound
    assert sha(FREEZE)=='794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09'
    runner=CANONICAL_REVIEW.with_name('parametric_fit.py');assert sha(runner)==binding['runner_source_sha256']
    for key in ['source_snapshot_before','source_snapshot_after']:
        assert read(execution[key]['path'])['files']['experiments/benchmark_20261019/parametric_fit.py']==sha(runner)
    source=inspect.getsource(original.audit);tree=ast.parse(source)
    uses=[n for n in ast.walk(tree) if isinstance(n,ast.Name) and n.id=='__file__'];assert len(uses)==1
    assert "Path(__file__).with_name('parametric_fit.py').resolve()" in source
    function=adapted();assert function.__code__ is original.audit.__code__
    assert all(function.__globals__[k] is v for k,v in original.audit.__globals__.items() if k!='__file__')
    freeze=read(FREEZE);assert not runner_check(original.audit,freeze,binding) and runner_check(function,freeze,binding)
    assert not runner_check(function,freeze,dict(binding,runner_source_sha256='0'*64))
    altered=json.loads(json.dumps(freeze))
    for entry in altered['recipe_sources']:
        if entry['path']==str(runner):entry['path']+='.wrong'
    assert not runner_check(function,altered,binding)
    jobs=[]
    def capture(identifier,argv,**kw):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=kw['gpu'],is_fit=kw['fit'],seconds=kw['seconds'],
            threads=kw['threads'],memory_gib=kw['memory'],disk_gib=kw['disk'],expected_outputs=list(map(str,kw['outputs'])),env=kw['env'])
        validate_job(spec,read(ROOT/'campaign.json'));jobs.append(spec)
    for identifier in [OLD,COST]:
        execution=read(ROOT/'jobs'/identifier/'receipt.json');assert execution['status']=='failed'
        spec=read(ROOT/'jobs'/identifier/'spec.json');successor(identifier,capture)
        for key in ['gpu','is_fit','seconds','threads','memory_gib','disk_gib','expected_outputs','env']:assert jobs[-1][key]==spec[key]
        if identifier==COST:assert jobs[-1]['argv']==spec['argv'] and all(not Path(p).exists() for p in spec['expected_outputs'])
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),original=bind(original.__file__),
        canonical_review=bind(CANONICAL_REVIEW),frozen_evaluation=bind(FREEZE),runner=bind(runner),
        failed_review=bind(REVIEW),fit_receipt=failed['fit_receipt'],fit_job=failed['job_receipt'],
        audit_code_object_unchanged=True,only_global_change='__file__: original canonical reviewer directory for the sole adjacent-runner lookup',
        sole_file_global_use_verified=True,original_wrong_directory_reproduced=True,
        actual_current_frozen_and_both_execution_snapshot_runner_hashes_match=True,
        wrong_hash_and_wrong_freeze_path_rejected=True,two_valid_same_resource_successors=jobs,
        no_fit_or_score_modified=True,completed_utc=now()))
    print('Wikipedia review lookup qualified: same complete audit, corrected runner directory; two bounded successors.',flush=True)


def validate():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__)) and q['original']==bind(original.__file__)
    for key in ['canonical_review','frozen_evaluation','runner','fit_receipt','fit_job']:assert bind(q[key]['path'])==q[key]
    return q


def admit():
    q=validate();assert bind(REVIEW)==q['failed_review'] and not ARCHIVE.exists()
    immutable(REG,dict(status='admitted',source=bind(Path(__file__)),qualification=bind(QUAL),
        failed_review=q['failed_review'],archived_failed_review=dict(path=str(ARCHIVE),sha256=q['failed_review']['sha256']),
        correction='Copied reviewer resolved its local directory instead of the frozen canonical runner directory. Rerun all existing audit checks; do not retrain or change model/coordinate artifacts.',registered_utc=now()))
    ARCHIVE.parent.mkdir(parents=True,exist_ok=True);os.replace(REVIEW,ARCHIVE);assert sha(ARCHIVE)==q['failed_review']['sha256']
    for identifier,suffix in [(OLD,'-runner-v2'),(COST,'-review-v2')]:
        immutable(ROOT/'queue-cancelled'/(identifier+'.json'),dict(successor=identifier+suffix,admission=bind(REG),
            reason='Retain failed review/cost attempt and rerun after the qualified canonical runner lookup correction.',cancelled_utc=now()))
        successor(identifier)
    print('Wikipedia failed review archived; complete review and cost-check successors admitted.',flush=True)


def run():
    q=validate();assert read(REG)['qualification']==bind(QUAL) and sha(ARCHIVE)==q['failed_review']['sha256']
    injected(original.main,audit=adapted())()


if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1] in ['qualify','admit']:globals()[sys.argv[1]]()
    else:run()
