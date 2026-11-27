"""Read-only review of four depth canaries, their full state and elapsed forecast."""
from common import *


def run():
    import torch
    from checkpoint_audit import audit_saved,typed_digest
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(2)
    p=PREFLIGHT
    initial,final,terminal=(read(p/f) for f in ['initial-complete.json','complete.json','terminal.json'])
    ex=read(p/'execution.json')
    assert terminal['status']=='complete' and terminal['all_workers_exited']
    assert terminal['complete_sha256']==sha256(p/'complete.json')
    assert final['prior_phase_sha256']==sha256(p/'initial-complete.json')
    assert sha256(p/'contract.json')==ex['contract_sha256']==final['contract_sha256']
    code=C/'identity-depth-cuda-code-v1'
    assert sha256(code/'manifest.json')==ex['manifest_sha256']
    for fn,v in read(code/'manifest.json').items():assert sha256(code/fn)==v
    for path,v in read(p/'contract.json')['input_sha256'].items():guard();assert sha256(path)==v
    assert initial['worker_pid']!=final['worker_pid']
    for rec in [initial,final]:
        stat=Path(f'/proc/{rec["worker_pid"]}/stat')
        assert not stat.exists() or stat.read_text().rsplit(')',1)[1].split()[19]!=rec['worker_start_ticks']
        assert rec['sampler_qualification']['independent_scalar_CDF_ranks_exact']
        assert not rec['production_fit_admitted'] and not rec['final_test_queries_used']
        assert rec['observed_whole_device_peak_bytes']<=30000000000
    audits={}
    for case in cases():
        name=case['name'];first,last=initial['cases'][name],final['cases'][name]
        assert first==read(p/name/'initial.json') and last==read(p/name/'qualification.json')
        assert first['continuous4_typed_state_sha256']==last['restored_state_sha256']
        assert last['status']=='passed' and last['fresh_process_continuous4_vs2_disk2_typed_state_exact']
        assert last['all_updates_discarded'] and last['total_preflight_overflow_retries']>=0
        for field,steps in [('timed_optimizer_steps',288),('restored_steps',4)]:
            rec=last[field]
            assert rec['original_model_step']==300000+steps
            assert rec['added_layer_step']==rec['normalizer_step']==steps
            assert rec['original_parameter_tensors']==12 and rec['added_parameter_tensors']==2
        identity=first['identity_qualification']
        assert identity['status']=='passed' and identity['initial_forward_witnesses']==1026
        assert all(v==0 for v in identity['initial_forward_max_errors'].values())
        assert min(identity['initial_added_weight_and_bias_gradient_norms'])>0
        assert first['numerical_qualification']['status']=='passed'
        saved_path=p/name/'split2.pt'
        assert sha256(saved_path)==first['split2_checkpoint_sha256']
        saved=torch.load(saved_path,map_location='cpu',weights_only=False)
        assert saved['binding']==first['binding']==last['binding']
        checks=audit_saved(saved,2)
        audits[name]={'split2_typed_state_sha256':typed_digest(saved),'split2_checks':checks,
                      'continuous_and_fresh_process_restored_digests_match':True,
                      'CUDA_initial_output_and_gradient_checks_reviewed':True}
        del saved
    forecast=600+1.5*sum(v['timed_seconds']*100000/256 for v in final['cases'].values())
    assert forecast==final['forecast_four100K_fits_seconds_50percent_plus600']
    path=p/'post-preflight-review.json';assert not path.exists()
    result={'status':'passed','utc':now(),'cases':audits,'all_bound_inputs_and_worker_identities_checked':True,
            'forecast_four100K_seconds':forecast,'complete_sha256':sha256(p/'complete.json'),
            'terminal_sha256':sha256(p/'terminal.json'),'source_sha256':sha256(Path(__file__)),
            'GPU_updates_repeated':False,'quality_evidence':False,'final_test_queries_used':False}
    write_json(path,result)
    print(json.dumps({'status':'passed','review_sha256':sha256(path),'forecast_seconds':forecast}))


if __name__=='__main__':run()
