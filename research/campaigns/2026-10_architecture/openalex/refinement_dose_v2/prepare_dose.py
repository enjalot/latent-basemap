"""Bind prospective scientific intent to executable code and immutable parents."""
import ast
import shutil
import subprocess
from dose_common import *

def run():
    started=time.monotonic();guard(rss_gib=4)
    if STUDY.exists() or CODE.exists():raise FileExistsError('Preserve coordinate-dose preparation')
    intent=read(INTENT)
    assert intent['start_updates']=={'2':50,'3':200} and intent['target_updates']=={'2':100,'3':500}
    assert intent['family_size']==54 and intent['bootstrap_seed']==2026101787
    failed=C/'refinement-dose-v1'
    assert read(failed/'terminal.json')['all_started_children_exited'] and not alive(read(failed/'window.json')['controller'])
    assert not (failed/'fit-admission.json').exists() and not any((failed/'fits').glob('*/i*/complete.json'))
    inputs=dict(intent['evidence_sha256']);needed=[failed/n for n in ['terminal.json','timing-refusal-review.json','full-restart-qualification.json','preparation-checks/complete.json','contract.json']]+[INTENT,AFFINITY_PARENT/'state.pkl',AFFINITY_PARENT/'complete.json',AFFINITY_PARENT/'contract.json',
        ROOT/'validation/query-metadata.json',ROOT/'qualified-selection/complete.json',C/'density-2m-v1/contract.json',
        C/'large-tsne-2m-v1/anchor_store_rows.u32.npy',ROOT/'training/uniform-2000000/graph/store_rows.u32.npy',
        C/'large-tsne-2m-v1/graph/anchor-vectors.f32.npy',C/'large-tsne-2m-v1/graph/complete.json',
        SEARCH/'nearest.u32.npy',SEARCH/'cosine.f32.npy',SEARCH/'complete.json']
    for p,h in inputs.items():checked(p,h)
    fingerprints=read(paths(2)['prior']/'fit/contract.json')['affinity_fingerprints']
    for d in [2,3]:
        p=paths(d);parent=read(p['prior']/'fit/contract.json');assert parent['affinity_fingerprints']==fingerprints
        receipt=read(p['snapshot']/'complete.json');assert receipt['completed_updates']==START[d]
        checked(p['snapshot']/'state.pkl',receipt['checkpoint_sha256'])
        checked(p['snapshot']/'anchors.f64.npy',receipt['coordinate_sha256'])
        checked(p['native'],read(C/f'training-generalization-v1/native-{d}d-complete.json')['files'][p['native'].name])
        assert read(p['leader']/'result-audit.json')['status']=='passed'
        assert read(p['leader']/'terminal.json')['all_children_exited'] and not alive(read(p['leader']/'window.json')['controller'])
        needed += [p['prior']/'contract.json',p['prior']/'fit/contract.json',p['prior']/'initialization.f64.npy',
            p['snapshot']/'state.pkl',p['snapshot']/'anchors.f64.npy',p['snapshot']/'complete.json',
            p['direct'],p['direct'].parent/'complete.json',p['native'],p['incumbent_map'],p['incumbent_map'].parent/'complete.json',
            MATH_PATHS[d],C/f'training-generalization-v1/native-{d}d-complete.json']
        for folder in [C/f'native-local-cap-v1/control-{d}d',p['incumbent_scores']]:
            for panel in ['original250k','density2m']:
                needed += [folder/panel/n for n in ['score.json','recall.f64.npy','continuity.f64.npy']]
    needed += [C/'density-2m-v1'/n for n in ['reference_store_rows.u32.npy','query_store_rows.u32.npy','query_source_rows.u32.npy']]
    for folder in [ROOT/'validation/source-truth',C/'density-2m-v1/source-truth']:
        needed += [folder/n for n in ['complete.json','offsets.u64.npy','reference_indices.u32.npy','mass.f64.npy']]
    for n in ['tsne.py','affinity.py','initialization.py']:needed.append(C/'tsne-env/lib/python3.12/site-packages/openTSNE'/n)
    for p in needed:guard(rss_gib=4);inputs[str(p)]=sha256(p)
    checked(AFFINITY_PARENT/'state.pkl',read(AFFINITY_PARENT/'complete.json')['checkpoint_sha256'])
    ids=np.load(C/'large-tsne-2m-v1/anchor_store_rows.u32.npy')
    np.testing.assert_array_equal(ids,np.load(ROOT/'training/uniform-2000000/graph/store_rows.u32.npy'))
    refs=np.load(C/'density-2m-v1/reference_store_rows.u32.npy');queries=np.load(C/'density-2m-v1/query_store_rows.u32.npy')
    np.testing.assert_array_equal(queries,np.arange(250000,255000))
    assert not np.intersect1d(ids,np.r_[refs,queries]).size
    assert not np.any((np.r_[ids,refs,queries]>=255000)&(np.r_[ids,refs,queries]<260000))
    fixture=np.arange(8*3*9).reshape(8,3,9)
    blocks=[];independent=[];matrix=np.column_stack([-np.eye(3,dtype=int),np.ones(3,dtype=int)])
    for i in [0,4]:
        blocks += [fixture[i+3]-fixture[i+j] for j in range(3)]
        independent.append(np.einsum('ck,kqm->qcm',matrix,fixture[i:i+4]).reshape(3,27))
    np.testing.assert_array_equal(np.concatenate(blocks,axis=1),np.concatenate(independent,axis=1))
    names=['dose_common.py','fit_dose.py','qualify_dose.py','score_dose.py','render_dose.py','run_dose.py','prepare_dose.py']
    for n in names:ast.parse(Path(__file__).with_name(n).read_text())
    CODE.mkdir();STUDY.mkdir()
    for n in names:shutil.copyfile(Path(__file__).with_name(n),CODE/n)
    write_json(CODE/'manifest.json',{n:sha256(CODE/n) for n in names})
    plan=dict(intent,prepared_utc=now(),intent_sha256=sha256(INTENT),input_sha256=inputs,affinity_fingerprints=fingerprints,
        dependencies={str(p):sha256(p/'manifest.json') for p in DEPENDENCIES+[MATH_PATHS[2].parent,MATH_PATHS[3].parent]},
        qualification='Exact full2M incumbent and zero-motion map replay before fitting;512warm restart canaries;full2M warm4vs2+disk2 and fresh timing beforeproduction.',
        coordinate_checkpoint='External-affinity full coordinates/gains/update/parameters; preserve immutable parents, child atomic rolling writes and final hardlinks.',
        host_rss_limit_gib=48,available_host_floor_gib=16,disk_free_floor_gib=150,cpu_fit_threads=16,cpu_score_threads=4,
        fit_window_seconds=9000,program_window_seconds=10200,additional_storage_plan_gib=0,combined_attempts_storage_plan_gib=3,
        retry_scope='Runtime-only successor after measured preproduction refusal; unchanged scientific intent and all54contrasts.')
    for key in ['start_updates','target_updates','optimization','transfer','controls','metrics','family_size','bootstrap_resamples','bootstrap_seed','screen']:
        assert plan[key]==intent[key]
    old_plan=read(failed/'contract.json')
    science_keys=['start_updates','target_updates','optimization','transfer','controls','metrics','family_size','bootstrap_resamples','bootstrap_seed','screen','affinity_fingerprints','dependencies']
    assert all(plan[k]==old_plan[k] for k in science_keys)
    for n in ['fit_dose.py','qualify_dose.py','score_dose.py','render_dose.py','run_dose.py']:
        assert sha256(CODE/n)==sha256(C/'refinement-dose-code-v1'/n),n
    expected=(C/'refinement-dose-code-v1/dose_common.py').read_text().replace("STUDY=C/'refinement-dose-v1';CODE=C/'refinement-dose-code-v1'","STUDY=C/'refinement-dose-v2';CODE=C/'refinement-dose-code-v2'")
    assert (CODE/'dose_common.py').read_text()==expected
    assert all(inputs[p]==digest for p,digest in old_plan['input_sha256'].items())
    write_json(STUDY/'scientific-settings-diff.json',{'status':'identical_scientific_settings_and_workers',
        'predecessor_contract_sha256':sha256(failed/'contract.json'),'checked_keys':science_keys,
        'all_predecessor_input_hashes_unchanged':True,'fit_window_seconds':[6000,9000],
        'program_window_seconds':[7200,10200],'extra_reservation_gib':0,'combined_reserved_gib':3})
    write_json(STUDY/'contract.json',plan)
    write_json(STUDY/'execution.json',{'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')})
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='16',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    command='import '+','.join(n[:-3] for n in names)
    result=subprocess.run([str(C/'tsne-env/bin/python'),'-c',command],cwd=CODE,env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr
    checks=STUDY/'preparation-checks';checks.mkdir()
    original=read(failed/'preparation-checks/complete.json')
    assert original['status']=='passed_incumbent_replay_and_warm_restart_canaries'
    write_json(checks/'complete.json',{'status':'passed_reused_unchanged_incumbent_and_canary_checks',
        'contract_sha256':sha256(STUDY/'contract.json'),'source_receipt':str(failed/'preparation-checks/complete.json'),
        'source_receipt_sha256':sha256(failed/'preparation-checks/complete.json'),
        'scientific_settings_diff_sha256':sha256(STUDY/'scientific-settings-diff.json'),
        'original_results':original,'repeated_small_canaries':False,'full2M_restart_and_timing_pending':True,
        'new_quality_scores_computed':False,'final_test_queries_used':False})
    result=subprocess.run(['/home/enjalot/code/latent-basemap/.venv/bin/python',str(CODE/'run_dose.py')],env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode!=0 and 'decision.json' in result.stderr
    assert not any((STUDY/n).exists() for n in ['window.json','fits','terminal.json'])
    write_json(STUDY/'preparation.json',{'status':'passed_preparation_only','completed_utc':now(),
        'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json'),
        'qualification_sha256':sha256(STUDY/'preparation-checks/complete.json'),
        'scientific_intent_unchanged':True,'input_bytes_and_disjoint_roles_rechecked':True,
        'all54_contrast_signs_checked':True,'imports_and_missing_decision_refusal_passed':True,
        'full2M_restart_and_timing_pending':True,'new_fit_admitted':False,
        'seconds':time.monotonic()-started,'final_test_queries_used':False})
    print(json.dumps({'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')}))

if __name__=='__main__':run()
