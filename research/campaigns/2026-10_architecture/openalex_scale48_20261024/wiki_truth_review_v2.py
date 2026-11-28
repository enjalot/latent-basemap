"""Qualify and admit review of the already registered two Wikipedia panels."""
from .common import *
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from experiments.benchmark_20261019 import review_public_truth_execution_v4 as previous
from experiments.benchmark_20261019 import review_public_truth_execution_wikipedia_v1 as reviewer
import ast
import copy
import sys
import tempfile

QUAL=ROOT/'reports/wikipedia-two-panel-review-qualification-v1.json'
REG=ROOT/'registrations/wikipedia-two-panel-review-v1.json'
ADMISSION=ROOT/'registrations/wikipedia4m-truth-admission-v1.json'
ROLES=['dev_queries','train_512k']


def request_path(role):return ROOT/'reports/truth-reviews/minilm-wikipedia-en'/(role+'.request.json')


def assertions(source):
    return {ast.dump(n,include_attributes=False) for n in ast.walk(ast.parse(Path(source).read_text())) if isinstance(n,ast.Assert)}


def qualify():
    assert not QUAL.exists() and not REG.exists()
    old=assertions(previous.__file__);new=assertions(reviewer.__file__);removed=old-new
    allowed=["n in (2000000, 4000000)","admitted['reference_populations'] == [n, 1000000, 3*n]",
        "actual_panels == ['ref-train-' + expected_scale, 'ref-heldout', '3x-train-' + expected_scale]",
        "set(config['only_panels']) == {'ref-train-'+scale, 'ref-heldout', '3x-train-'+scale}","len(receipt['pairs']) == 3"]
    expected={ast.dump(ast.parse('assert '+x).body[0],include_attributes=False) for x in allowed}
    assert removed==expected
    evidence=[];rejections=[]
    with tempfile.TemporaryDirectory(prefix='wiki-two-panel-review-',dir=ROOT/'data') as temp:
        folder=Path(temp)
        for role in ROLES:
            rp=request_path(role);req=read(rp);assert len(req['jobs'])==1 and req['jobs'][0]['admission']==bind(ADMISSION)
            result=reviewer.review(ROOT,rp,folder/(role+'.json'))
            assert result['status']=='passed' and not result['failures'] and len(result['jobs'][0]['panels'])==2
            assert [p['reference_rows'] for p in result['jobs'][0]['panels']]==[4000000,1000000]
            evidence.append(dict(role=role,request=bind(rp),panels=[dict(reference_rows=p['reference_rows'],truth=p['truth']) for p in result['jobs'][0]['panels']]))
        rp=request_path(ROLES[0]);entry=read(rp)['jobs'][0]
        receipt_path=Path(entry['truth_receipt']['path']);manifest_path=Path(read(ADMISSION)['jobs'][0]['manifest']['path'])
        def reject(label,changes):
            def reader(path):
                value=copy.deepcopy(read(path));change=changes.get(str(path))
                return change(value) if change else value
            output=folder/(label+'.json')
            try:injected(reviewer.review,read=reader)(ROOT,rp,output)
            except AssertionError:assert not output.exists();rejections.append(label)
            else:raise AssertionError('Invalid review accepted: '+label)
        def populations(v):
            for j in v['jobs']:j['reference_populations']=[4000000,1000000,12000000]
            return v
        def dataset(v):
            for j in v['jobs']:j['dataset']='minilm-mix'
            return v
        def duplicate(v):v['pairs'][1]=copy.deepcopy(v['pairs'][0]);return v
        def panel(v):v['config']['only_panels'].append('3x-train-4m');return v
        def missing_role(v):v['role_id_arrays']['proj_8m']='not-admitted.npy';return v
        def protected(v):v['test_vectors_opened']=True;return v
        def snapshot(v):v['code_sha256'][next(iter(v['code_sha256']))]='0'*64;return v
        reject('third-population',{str(ADMISSION):populations})
        reject('wrong-dataset',{str(ADMISSION):dataset})
        reject('duplicate-panel',{str(receipt_path):duplicate})
        reject('third-config-panel',{str(receipt_path):panel})
        reject('unadmitted-projection-role',{str(manifest_path):missing_role})
        reject('protected-vectors',{str(receipt_path):protected})
        reject('changed-code-snapshot',{str(receipt_path):snapshot})
        first=read(receipt_path)['pairs'][0];truth_path=Path(first['truth_dir'])/'truth.json'
        def failed_witness(v):v['cuda_receipt']['global_scalar_witnesses']['passed']=False;return v
        def failed_pair(v):v['pairs'][0]['cuda_receipt']['global_scalar_witnesses']['passed']=False;return v
        reject('failed-global-witness',{str(receipt_path):failed_pair,str(truth_path):failed_witness})
        ordinary=read(ROOT/'reports/truth-reviews/minilm-mix/dev_queries.json')['request']['path']
        try:reviewer.review(ROOT,Path(ordinary),folder/'ordinary-three-panel.json')
        except AssertionError:rejections.append('ordinary-three-panel-workload')
        else:raise AssertionError('Wikipedia-only review accepted another dataset')
    immutable(QUAL,dict(status='passed',source=bind(__file__),reviewer=bind(reviewer.__file__),previous_reviewer=bind(previous.__file__),
        admission=bind(ADMISSION),original_scope=read(ADMISSION)['registration'],unchanged_original_assertions=len(old&new),
        exactly_five_scope_assertions_replaced=True,strict_dataset_and_partial_scope_and_panel_order_checks_added=True,
        both_actual_completed_public_truth_roles_passed=evidence,negative_scope_and_integrity_cases_rejected=rejections,
        original_truth_outputs_and_execution_receipts_unchanged=True,no_source_vectors_opened=True,no_queue_written=True,completed_utc=now()))
    print('Wikipedia two-panel reviewer qualified;',len(old&new),'original assertions retained;',len(rejections),'negative cases.',flush=True)


def validate():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(__file__)
    for key in ['reviewer','previous_reviewer','admission','original_scope']:assert bind(q[key]['path'])==q[key]


def stage():
    validate();assert not REG.exists();entries=[]
    for role in ROLES:
        old='bench4m-minilm-wikipedia-en-truth-'+role+'-review';new=old+'-two-panel-v2'
        receipt=ROOT/'jobs'/old/'receipt.json';assert read(receipt)['status']=='failed'
        queue=read(ROOT/'queue'/(old+'.json'));spec=read(queue['job']['path'])
        assert not any(Path(p).exists() for p in spec['expected_outputs'])
        immutable(ROOT/'queue-cancelled'/(old+'.json'),dict(reason='Generic reviewer expected three panels; original Wikipedia scope explicitly admits only4M training and1M heldout. Qualified two-panel reviewer retains all other integrity assertions.',
            successor=new,failed_receipt=bind(receipt),qualification=bind(QUAL),cancelled_utc=now()))
        job(new,[PYTHON,'-m',MODULE+'.wiki_truth_review_v2','review',role],seconds=spec['seconds'],threads=spec['threads'],memory=spec['memory_gib'],disk=spec['disk_gib'],
            outputs=spec['expected_outputs'],dependencies=[*queue['dependencies'],REG,QUAL],priority=queue['priority'],env=spec['env'])
        entries.append(dict(role=role,original_queue=bind(ROOT/'queue'/(old+'.json')),failed_review=bind(receipt),job=bind(ROOT/'specs'/(new+'.job.json'))))
    immutable(REG,dict(status='admitted',source=bind(__file__),reviewer=bind(reviewer.__file__),qualification=bind(QUAL),original_truth_admission=bind(ADMISSION),jobs=entries,
        original12m_union_still_unavailable=True,truth_not_recomputed=True,all_other_integrity_assertions_retained=True,registered_utc=now()))
    print('Two Wikipedia scope-review successors admitted.',flush=True)


def review(role):
    validate();r=read(REG);assert r['source']==bind(__file__) and r['qualification']==bind(QUAL) and role in ROLES
    path=request_path(role);reviewer.review(ROOT,path,path.with_name(role+'.json'))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
