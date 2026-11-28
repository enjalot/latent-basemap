"""Metadata-only admission and closure for the noon campaign checkpoint."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from .manager_checkpoint_0808_v1 import ROOT, REPO, read, sha, bind, bound, execute, save


def arg(spec, key):
    a=spec['argv']; return a[a.index(key)+1]


def main():
    previous=ROOT/'reports/score-reviews/full-dino2m-U2d-dev-score-manager-admission-v1.json'
    assert sha(previous)=='60f2056f994135b61d05b9872b20c6c1d6c14be873cd316381117a50d7a5bf6e'
    prior=read(previous); assert prior['status'] in ('passed','admitted') and not prior.get('failures')
    oldid='monet-dino-full-rowwise2m-U2-d-dev_queries-ref_train_2m-score-dev-v2'
    old=read(ROOT/'jobs'/oldid/'spec.json')
    retry=ROOT/'jobs/specs/monet-dino-full-rowwise2m-U2-d-dev-v3-retry-v1/monet-dino-full-rowwise2m-U2-d-dev_queries-ref_train_2m-score-dev-v3-retry-v1.job.json'
    assert sha(retry)=='91963a6628b85d5b337393536c650a585631dc3bd3119f246e3e8886c17ed7ff'
    new=read(retry); expected=json.loads(json.dumps(old));expected['id']=new['id']; expected['expected_outputs']=new['expected_outputs']; expected['argv'][expected['argv'].index('--out')+1]=arg(new,'--out')
    assert expected==new
    assert not (ROOT/'jobs'/new['id']).exists() and all(not Path(p).exists() for p in new['expected_outputs'])
    assert not (ROOT/'jobs'/oldid/'receipt.json').exists()
    reconciliation=ROOT/'reports/score-reviews/metrics-full-dino-U2d-dev-launch-reconciliation-v2.json'
    assert sha(reconciliation)=='4b9790666446ba7521969395e6b80f61d82ba7e9062c61c4d2a34365626e9295'
    deps={f'experiments/benchmark_20261019/{n}.py':sha(REPO/f'experiments/benchmark_20261019/{n}.py') for n in ('metrics','map_rank_tree','source_store','source_views','truth','schema')}
    old_snapshot=read(read(ROOT/'jobs'/oldid/'state.json')['source_snapshot_before']['path'])['files']
    assert all(old_snapshot[k]==v for k,v in deps.items())
    save(ROOT/'reports/score-reviews/full-dino2m-U2d-dev-train-retry-manager-admission-v1.json',{'schema':'manager-identical-input-score-retry-admission-v1','admitted':True,'prior_admission':bind(previous),'interrupted_spec':bind(ROOT/'jobs'/oldid/'spec.json'),'retry_spec':bind(retry),'reconciliation':bind(reconciliation),'unchanged_dependencies':deps,'only_changes':['job ID','fresh output directory'],'interrupted_attempt_accepted':False})

    invpath=ROOT/'reports/score-reviews/pca768-2m-N2-sealed-witnesses-v2/inventory.json'
    assert sha(invpath)=='da585c4a97d4b56c17eda7deaaffb9c0dc4e33b066eb83a9ff962f5ebbbc43db'
    inv=read(invpath); pub=bound(inv['score_publication']); assert pub['status']=='published' and len(inv['entries'])==3
    witness=REPO/'experiments/benchmark_20261019/exact_map_rank_witness.py'
    assert sha(witness)=='61caf6f9376b80e48c8e68c9a839f43fd995ddc9b9ad3a84aaf1c0c8135a0d7c'
    names=set()
    for e in inv['entries']:
        for key in ('score_spec','witness_spec','summary','score_receipt','test_gate'):
            assert sha(e[key]['path'])==e[key]['sha256']
        score=read(e['score_spec']['path']); job=read(e['witness_spec']['path']); summary=read(e['summary']['path']); receipt=read(e['score_receipt']['path'])
        assert bind(e['score_spec']['path']) in pub['jobs'] and e['test_gate']==pub['gate']
        assert receipt['status']=='complete' and receipt['returncode']==0
        assert score==read(Path(e['score_receipt']['path']).with_name('spec.json'))
        config=json.loads(arg(score,'--config')); ident=summary['comparison_identity']
        assert config['dataset_id']==summary['identity']['config']['user']['dataset_id']=='monet-dino-pca768'
        assert ident['training_rows']==2_000_000 and ident['method']=='N2' and ident['query_role']=='test_queries'
        assert ident['reference_panel']==e['reference_panel'];names.add(e['reference_panel'])
        assert summary['test_gate']['path']==e['test_gate']['path'] and summary['test_gate']['sha256']==e['test_gate']['sha256']
        expected_argv=[str(REPO/'.venv/bin/python'),'-m','experiments.benchmark_20261019.exact_map_rank_witness','--summary',e['summary']['path']]
        for flag in ('--query-map','--reference-map','--query-ids','--reference-ids','--truth-dir'):expected_argv.extend([flag,arg(score,flag)])
        expected_argv.extend(['--out',e['witness_output']]);assert job['argv']==expected_argv
        assert job['threads']==1 and job['memory_gib']==2 and job['seconds']==600 and not job['gpu'] and not job['is_fit']
        assert job['expected_outputs']==[e['witness_output']] and not Path(e['witness_output']).exists() and not (ROOT/'jobs'/job['id']).exists()
    assert names=={'ref_train_2m','ref_heldout_1000000','train_union_proj_3x_2m'}
    save(ROOT/'reports/score-reviews/pca2m-N2-sealed-witness-manager-admission-v2.json',{'schema':'manager-sealed-witness-admission-v1','admitted':True,'inventory':bind(invpath),'publication':inv['score_publication'],'witness_source':bind(witness),'entries':inv['entries']})

    cp=ROOT/'reports/openalex2m-completion-audit-v3/candidate-v3-20261020T115004Z.json'
    assert sha(cp)=='ce65d4d259d024d3daff8aa6f1179cc99f62aedf524d2f8c2495ca6feadb440d'; audit=read(cp)
    source='experiments/benchmark_20261019/audit_openalex2m_cell_completion_v3.py'; test='experiments/benchmark_20261019/tests/test_openalex2m_cell_completion_v3.py'
    deps={source:'eeff38b92df7b064413fa97318b4876c3a52bc5d60c4a400d83e56359591fb69',test:'e38b9af7ad4b60100a4a82d7e9883fc9115ceb9b58aad7dd053c78550e9e9673'}
    qual=execute('openalex2m-cell-completion-v3-tests-20261020T1149Z',deps)
    execution=execute('openalex2m-cell-completion-v3-audit-20261020T1150Z',{source:deps[source]})
    junit=ROOT/'reports/openalex2m-completion-audit-v3/tests/junit-v3.xml';suites=ET.parse(junit).getroot().iter('testsuite'); stats=[s.attrib for s in suites]
    assert sum(int(s['tests']) for s in stats)==6 and not any(int(s.get(k,0)) for s in stats for k in ('failures','errors','skipped'))
    for b in audit['authority'].values(): assert sha(b['path'])==b['sha256']
    assert audit['all_target_cells_scientifically_complete'] is True and audit['campaign_matrix_complete'] is False
    board=read(ROOT/'reviews.json'); snap=read(audit['authority']['reviews_snapshot']['path']); checked=[]
    for cell in audit['cells']:
        assert cell['dataset']=='openalex-denseon' and cell['training_rows']==2_000_000 and cell['method'] in ('N2','U2-d','U2-n60')
        assert cell['scientific_cell_complete'] and not cell['missing_requirements'] and cell['cost']['passed']
        old=next(c for c in snap['cells'] if (c['dataset'],c['size'],c['method'])==(cell['dataset'],cell['training_rows'],cell['method']))
        now=next(c for c in board['cells'] if (c['dataset'],c['size'],c['method'])==(cell['dataset'],cell['training_rows'],cell['method']))
        assert now==old
        refs=[]
        for k,c in cell['checks'].items():
            assert c.get('passed',True) and not c.get('failures')
            if c.get('path'): assert sha(c['path'])==c['sha256'];refs.append({'kind':k,'path':c['path'],'sha256':c['sha256']})
        checked.append({'dataset':cell['dataset'],'size':cell['training_rows'],'method':cell['method'],'scientific_cell_complete':True,'evidence':refs})
    assert len(checked)==3
    save(ROOT/'reports/openalex2m-completion-audit-v3/manager-completion-review-v1.json',{'schema':'manager-scientific-cell-completion-review-v1','candidate':bind(cp),'qualification':qual,'execution':execution,'junit':bind(junit),'cells':checked,'campaign_matrix_complete':False,'scope':'Three registered OpenAlex 2M cells; all 88 matrix cells remain separately tracked; total campaign cost has an explicit snapshot cutoff.'})

if __name__=='__main__':main()
