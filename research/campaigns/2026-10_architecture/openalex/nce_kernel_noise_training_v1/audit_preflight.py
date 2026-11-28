"""Read-only independent binding, state-counter and receipt audit of discarded canaries."""
from common import *


def run():
    import torch
    from state import digest
    p = PREFLIGHT
    initial, final, terminal = read(p/'initial-complete.json'), read(p/'complete.json'), read(p/'terminal.json')
    ex = read(p/'execution.json')
    assert terminal['status'] == 'complete' and terminal['all_workers_exited']
    assert terminal['complete_sha256'] == sha256(p/'complete.json')
    assert final['prior_phase_sha256'] == sha256(p/'initial-complete.json')
    assert sha256(p/'contract.json') == ex['contract_sha256'] == final['contract_sha256']
    code = C/'nce-kernel-noise-cuda-code-v1'
    assert sha256(code/'manifest.json') == ex['manifest_sha256']
    for name, value in read(code/'manifest.json').items():
        assert sha256(code/name) == value
    for name, value in read(p/'contract.json')['input_sha256'].items():
        assert sha256(name) == value
    assert initial['worker_pid'] != final['worker_pid']
    for rec in [initial, final]:
        stat = Path(f'/proc/{rec["worker_pid"]}/stat')
        assert not stat.exists() or stat.read_text().rsplit(')',1)[1].split()[19] != rec['worker_start_ticks']
        assert rec['sampler_qualification']['independent_scalar_CDF_ranks_exact']
        assert not rec['production_fit_admitted'] and not rec['final_test_queries_used']
        assert rec['observed_whole_device_peak_bytes'] <= 30000000000
    audits = {}
    for case in cases():
        name = case['name']
        first, last = initial['cases'][name], final['cases'][name]
        assert first == read(p/name/'initial.json') and last == read(p/name/'qualification.json')
        assert first['continuous4_typed_state_sha256'] == last['restored_state_sha256']
        assert last['status'] == 'passed' and last['fresh_process_continuous4_vs2_disk2_typed_state_exact']
        assert last['all_updates_discarded'] and last['total_preflight_overflow_retries'] == 0
        assert last['timed_optimizer_steps'] == {'model_step':300288, 'normalizer_step':288}
        assert last['restored_steps'] == {'model_step':300004, 'normalizer_step':4}
        saved_path = p/name/'split2.pt'
        assert sha256(saved_path) == first['split2_checkpoint_sha256']
        saved = torch.load(saved_path,map_location='cpu',weights_only=False)
        assert saved['binding'] == first['binding'] == last['binding']
        assert saved['completed_additional'] == 2 and saved['additional_overflows'] == 0
        groups = saved['optimizer']['param_groups']
        counters = saved['optimizer']['state']
        assert {int(counters[i]['step']) for i in groups[0]['params']} == {300002}
        assert {int(counters[i]['step']) for i in groups[1]['params']} == {2}
        assert len(saved['model']) > 0 and saved['generator'].numel() > 0 and saved['cuda_rng']
        audits[name] = {'split2_typed_state_sha256':digest(saved), 'split2_counters_checked':True,
                       'continuous_vs_separate_process_restored_digests_match':True}
        del saved
    forecast = 600+1.5*sum(v['timed_seconds']*100000/256 for v in final['cases'].values())
    assert forecast == final['forecast_eight100K_fits_seconds_50percent_plus600']
    result = {'status':'passed','utc':now(),'cases':audits,'all_source_hashes_and_worker_identities_checked':True,
              'forecast_eight100K_seconds':forecast,'complete_sha256':sha256(p/'complete.json'),
              'terminal_sha256':sha256(p/'terminal.json'),'GPU_updates_repeated':False,
              'quality_evidence':False,'final_test_queries_used':False}
    path = p/'post-preflight-review.json'
    assert not path.exists()
    write_json(path,result)
    print(json.dumps({'status':'passed','audit_sha256':sha256(path),'forecast_seconds':forecast}))


if __name__ == '__main__':
    run()
