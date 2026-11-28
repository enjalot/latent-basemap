"""Post-exit binding and decision review, distinct from the frozen executor."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import numpy as np

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S=C/'refined-mode-affine-blend-v1'


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run():
    summary,audit,resource=(read(S/n) for n in ['summary.json','result-audit.json','resource-complete.json'])
    assert summary['status']=='complete' and audit['status']=='passed' and resource['worker_exited']
    assert audit['summary_sha256']==sha(S/'summary.json') and resource['terminal_sha256']==sha(S/'terminal.json')
    assert summary['family_size']==108 and summary['bootstrap_draws']==100000 and summary['bootstrap_seed']==2026101836
    for filename in ['launch.json','worker-launch.json']:
        launch=read(S/filename);p=Path(f'/proc/{launch["pid"]}/stat')
        if p.exists():
            f=p.read_text().rsplit(')',1)[1].split()
            assert f[19]!=launch['start_ticks'] or f[0]=='Z'
    plan=read(S/'contract.json');ex=read(S/'execution.json')
    assert ex['contract_sha256']==summary['contract_sha256']==sha(S/'contract.json')
    assert plan['intent_sha256']==sha(C/'refined-mode-affine-blend-intent-v1/intent.json')
    for path,digest in plan['input_sha256'].items():assert sha(path)==digest
    code=C/'refined-mode-affine-blend-code-v1'
    assert sha(code/'manifest.json')==ex['manifest_sha256']
    for filename,digest in read(code/'manifest.json').items():assert sha(code/filename)==digest
    delta=np.load(S/'paired-query-differences.f64.npy');boot=np.load(S/'bootstrap-differences.f64.npy')
    assert delta.shape==(5000,108) and boot.shape==(100000,108)
    assert sha(S/'paired-query-differences.f64.npy')==summary['paired_sha256']
    assert sha(S/'bootstrap-differences.f64.npy')==summary['bootstrap_sha256']
    intervals=np.quantile(boot,[.025/108,1-.025/108],axis=0).T
    reviewed=[]
    for i,row in enumerate(summary['comparisons']):
        name=row['key'];results=[]
        receipt=read(S/'maps'/name/'complete.json')
        assert receipt==summary['geometry'][name] and receipt['max_total_displacement']<=5
        assert sha(S/'maps'/name/'coordinates.f32.npy')==receipt['coordinate_sha256']
        for ci,control in enumerate(['direct300K','support4M']):
            off=(2*i+ci)*9;rec=row['controls'][control];diff=delta[:,off:off+9].mean(0)
            np.testing.assert_allclose(diff,rec['difference'],atol=1e-14,rtol=0)
            np.testing.assert_allclose(intervals[off:off+9],rec['family95_intervals'],atol=1e-14,rtol=0)
            minimum=.01 if control=='direct300K' else .005
            tight=diff[0]>=minimum and diff[4]>=minimum and intervals[off,0]>0 and intervals[off+4,0]>0
            retained=min(np.delete(diff,[0,4]))>=-.005 and rec['minimum_recall_and_continuity_cohort_macro_difference']>=-.01
            assert bool(tight)==rec['tight_gain_passed'] and bool(retained)==rec['retention_passed']
            assert bool(tight and retained)==rec['screen_passed'];results.append(bool(tight and retained))
        assert all(results)==row['passes_both_controls_and_geometry']
        reviewed.append({'case':name,'passes':all(results),'maximum_displacement':receipt['max_total_displacement']})
    result={'status':'passed','utc':datetime.now(timezone.utc).isoformat(),'summary_sha256':sha(S/'summary.json'),
        'result_audit_sha256':sha(S/'result-audit.json'),'all_input_hashes_rechecked':True,
        'all108_saved_intervals_and12_screens_recomputed':True,'workers_exited':True,'cases':reviewed,
        'source_sha256':sha(Path(__file__)),'final_test_queries_used':False}
    with (S/'post-exit-review.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))


if __name__=='__main__':run()
