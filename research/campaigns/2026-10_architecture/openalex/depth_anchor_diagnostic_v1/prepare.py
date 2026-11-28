"""Freeze four deeper-head diagnostics after the two2D main-panel endpoints."""
import ast
import os
from pathlib import Path
import shutil
import subprocess
import analyze as a


def run():
    C,ROOT,S,D,N,T,P=a.C,a.ROOT,a.STUDY,a.CODE,a.NCE,a.TRAIN,a.PRIOR
    read,write,sha=a.read,a.write_json,a.sha256
    source=Path(__file__).parent
    assert not S.exists() and not D.exists()
    for p in source.glob('*.py'):ast.parse(p.read_text())
    assert Path(a.map_witnesses.__code__.co_filename).parent==C/'training-generalization-code-v1'
    actual=Path(a.map_recall.__code__.co_filename)
    assert actual.parent==C/'training-generalization-code-v1'
    assert sha(actual)==sha(C/'priority-code-v1/score_validation.py')
    assert read(P/'result-audit.json')['status']=='passed'
    assert read(P/'result-audit.json')['summary_sha256']==sha(P/'summary.json')
    inputs=[T/name for name in ['contract.json','identity-audit.json','truth-complete.json',
        'training_query_indices.u32.npy','development_query_indices.u32.npy','reference_store_rows.u32.npy',
        'query_store_rows.u32.npy','offsets.u64.npy','truth_indices.u32.npy','truth_mass.f64.npy','source_boundary.f64.npy']]
    inputs += [P/name for name in ['contract.json','summary.json','result-audit.json']]
    inputs += [N/'contract.json',N/'execution.json',ROOT/'training/uniform-2000000/graph/store_rows.u32.npy',
               C/'density-2m-v1/query_store_rows.u32.npy']
    for d in [2,3]:
        for kind in ['native','refined']:
            p=P/f'scores/{kind}-{d}d-recall.f64.npy'
            assert sha(p)==read(P/'summary.json')['records'][f'{kind}-{d}d']['recall_sha256']
            inputs.append(p)
    matched=C/'nce-anchor-diagnostic-v1'
    assert read(matched/'result-audit.json')['status']=='passed'
    assert read(matched/'result-audit.json')['summary_sha256']==sha(matched/'summary.json')
    inputs += [matched/name for name in ['contract.json','summary.json','result-audit.json']]
    for d in [2,3]:
        for kernel in ['native','student']:
            p=matched/f'scores/{d}d-{kernel}-high-recall.f64.npy'
            assert sha(p)==read(matched/'summary.json')['records'][f'{d}d-{kernel}-high']['recall_sha256']
            inputs.append(p)
    old=read(P/'contract.json')['input_sha256']
    for p in inputs:
        if str(p) in old:assert sha(p)==old[str(p)]
    deps=[C/name for name in ['priority-code-v1','training-generalization-code-v1',
                            'tsne-anchor-diagnostic-code-v1','identity-depth-training-code-v2']]
    for p in deps:
        for name,value in read(p/'manifest.json').items():assert sha(p/name)==value
    D.mkdir()
    for p in source.glob('*.py'):shutil.copy2(p,D/p.name)
    write(D/'manifest.json',{p.name:sha(p) for p in sorted(D.glob('*.py'))})
    S.mkdir()
    plan={'status':'registered_before_new_training_anchor_diagnostic','utc':a.now(),
        'cases':read(N/'contract.json')['cases'],'budgets':a.BUDGETS,
        'main_depth_quality_already_available_at_registration':{str(p):sha(p) for p in sorted((N/'scores').glob('*/*/complete.json'))},
        'adaptive_scope':'Diagnostic registered after both2D deeper main-panel100K endpoints; all four depth arms retained. Training-anchor quality not yet inspected.',
        'source_k':15,'references':1999488,'training_queries':512,'unseen_queries':512,
        'roles':'Same fixed training/unseen query identities and1,999,488 training references as the existing training-generalization/short-tSNE diagnostic. All512 training queries excluded from references.',
        'coordinates':'Every final100K deeper head, raw actual2M training positions and raw direct predictions for512 unseen development queries. No alignment, cap, or new projection.',
        'controls':['native300K','short2M-tSNE2D50/3D200','matchedSmallerNCE'],
        'interpretation':'Descriptive training-coordinate versus unseen-query recovery; helps distinguish fitted-coordinate weakness from solely unseen insertion. No parameter selection or primary promotion.',
        'limitations':['Training queries participated in model fitting.',
            'Training and unseen query groups are different papers, so their difference alone is not a causal generalization effect.',
            'This reference population differs from the main2M unseen-reference panel.',
            'Short-tSNE controls use actual fitted training anchors and bounded affine unseen placement; NCE uses direct raw heads.',
            'The controls here retain2M support to match training identities; the main practical control remains the new4M map.',
            'Development queries are reused; final5K remain sealed.'],
        'CPU_threads':4,'wait_for_affinity_fit_exit_resource_only':False,'maximum_RSS_gib':4,
        'host_available_floor_gib':16,'disk_free_floor_gib':150,'additional_storage_plan_gib':.02,
        'maximum_active_analysis_seconds':1800,'deadline_timestamp':1792283067,
        'new_fits':False,'GPU_used':False,'final_test_queries_used':False,
        'dependencies':{str(p):sha(p/'manifest.json') for p in deps},
        'input_sha256':{str(p):sha(p) for p in sorted(set(inputs))}}
    write(S/'contract.json',plan)
    write(S/'execution.json',{'contract_sha256':sha(S/'contract.json'),'manifest_sha256':sha(D/'manifest.json')})
    a.qualify()
    write(S/'preparation.json',{'status':'passed','utc':a.now(),'AST_import_resolution_and_all_input_hashes_checked':True,
        'scorer_resolves_to':str(actual),'scorer_byte_identical_to_priority':True,
        'all4_fixed_cases_retained':True,'source_truth_and_identity_receipts_reused':True,'new_diagnostic_quality_read':False})
    comparison=Path('/home/enjalot/code/latent-basemap/experiments/openalex/comparison.json')
    obj=read(comparison);fc=obj['fidelity_campaign'];assert 'depth_anchor_diagnostic' not in fc
    fc['storage_plan_gib_with_registered_followups']=round(fc['storage_plan_gib_with_registered_followups']+.02,2)
    fc['depth_anchor_diagnostic']={'status':'waiting_for_immutable_checkpoints','root':str(S),'code':str(D),
        **read(S/'execution.json'),'cases':4,'new_fits':False,'additional_storage_plan_gib':.02,'final_test_queries_used':False}
    write(comparison,obj)
    with (S/'worker.log').open('x') as log:
        proc=subprocess.Popen(['nice','-n','10','/home/enjalot/code/latent-basemap/.venv/bin/python','-u',str(D/'analyze.py')],
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',
                MKL_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1'))
    launch={'utc':a.now(),'pid':proc.pid,'start_ticks':Path(f'/proc/{proc.pid}/stat').read_text().rsplit(')',1)[1].split()[19],
            **read(S/'execution.json')}
    write(S/'launch.json',launch)
    obj=read(comparison);obj['fidelity_campaign']['depth_anchor_diagnostic']['launch']=launch;write(comparison,obj)
    print(a.json.dumps({'launch':launch,'registered_inputs':len(plan['input_sha256']),
        'storage_plan_gib':obj['fidelity_campaign']['storage_plan_gib_with_registered_followups']}))


if __name__=='__main__':run()
