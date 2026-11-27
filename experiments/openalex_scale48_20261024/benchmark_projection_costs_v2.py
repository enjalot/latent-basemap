"""Role-matched insertion cost forecasts, with fit and batch effects explicit."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import csv
import io
import math
import sys


REG = ROOT/'registrations/benchmark-projection-cost-forecast-v2.json'
QUAL = ROOT/'reports/benchmark-projection-cost-qualification-v2.json'
ROLES = ('dev_queries', 'ref_heldout', 'projection')
INTERPRETATION = (
    'Insertion-only wall time is the sum of the three role timers. Runner elapsed time also '
    'includes loading, setup and receipt production. Complete scheduler wall time additionally '
    'includes process startup and, for batch1024 successors, the per-fit equivalence witness. '
    'Source search, fitting and scoring are excluded and accounted for elsewhere. Forecasts '
    'match each role separately before summing, so changing the projection population does '
    'not silently change the workload. Constant per-row cost and a historical two-support '
    'power model are descriptive alternatives, not universal complexity laws. Contention, '
    'batch128-to1024 implementation changes, fixed-reference hashing and different reference '
    'geometry can affect timings. No timing uncertainty is inferred from two observations.')


def predict(history, target_rows, target_support=4000000):
    assert len(history) in (1, 2) and set(target_rows) == set(ROLES)
    old = sorted(history, key=lambda v: v['training_rows'])
    last = old[-1]
    assert last['training_rows'] < target_support
    output = {}
    for role in ROLES:
        rows = int(target_rows[role]); assert rows > 0
        previous = last['roles'][role]
        rate = previous['seconds']/previous['rows']; assert rate > 0
        values = dict(target_rows=rows, historical_seconds_per_row=rate,
                      constant_per_row_seconds=rows*rate)
        if len(old) == 2:
            first = old[0]['roles'][role]
            first_rate = first['seconds']/first['rows']; assert first_rate > 0
            exponent = math.log(rate/first_rate)/math.log(last['training_rows']/old[0]['training_rows'])
            values.update(historical_per_row_support_exponent=exponent,
                two_support_power_seconds=rows*rate*(target_support/last['training_rows'])**exponent)
        output[role] = values
    names = ['constant_per_row_seconds']+(['two_support_power_seconds'] if len(old) == 2 else [])
    return dict(roles=output, insertion_seconds={k:sum(v[k] for v in output.values()) for k in names},
                historical_runner_overhead_seconds=last['runner_overhead_seconds'])


def qualify():
    def record(n, factor):
        return dict(training_rows=n, runner_overhead_seconds=7,
                    roles={r:dict(rows=k, seconds=k*factor) for r,k in zip(ROLES,[4,100,200])})
    rows = dict(zip(ROLES,[4,100,400]))
    result = predict([record(100,2),record(200,2)], rows, 400)
    assert result['insertion_seconds']['constant_per_row_seconds'] == 1008
    assert result['insertion_seconds']['two_support_power_seconds'] == 1008
    result = predict([record(100,1),record(200,2)], rows, 400)
    assert result['insertion_seconds']['two_support_power_seconds'] == 2016
    assert all(v['historical_per_row_support_exponent'] == 1 for v in result['roles'].values())
    unchanged = predict([record(200,2)],dict(zip(ROLES,[4,100,200])),400)
    assert unchanged['insertion_seconds'] == {'constant_per_row_seconds':608}
    assert unchanged['historical_runner_overhead_seconds'] == 7
    for bad in [dict(rows, projection=0), {'dev_queries':4,'ref_heldout':100}]:
        try: predict([record(200,2)],bad,400)
        except AssertionError: pass
        else: raise AssertionError('Invalid role workload accepted')
    sample={'z':2,'a':1}
    digest=hashlib.sha256(json.dumps(sample,sort_keys=True).encode()).hexdigest()
    assert digest==hashlib.sha256(b'{"a": 1, "z": 2}').hexdigest()
    assert digest!=hashlib.sha256(json.dumps(sample,sort_keys=True,indent=2).encode()).hexdigest()
    immutable(QUAL,dict(status='passed',scheduler_semantic_hash_distinguished_from_file_hash=True,role_workload_normalization=True,
        per_row_support_power_replay=True,partial_projection_workload=True,
        one_support_missingness=True,invalid_workloads_rejected=True,
        source=bind(Path(__file__)),completed_utc=now()))


def measured(projection_path, fit_path, review_path):
    projection, fit, review = map(read,[projection_path,fit_path,review_path])
    assert projection['status'] == fit['status'] == 'complete'
    assert review['status'] == 'passed' and not review['failures']
    assert review['fit_receipt'] == bind(fit_path)
    assert projection['fit_receipt_sha256'] == sha(fit_path)
    assert Path(projection['fit_receipt_path']).resolve() == Path(fit_path).resolve()
    assert projection['training_size'] == fit['training_size']
    assert projection['dimension'] == fit['parameters']['dimension']
    assert projection['saved_train_coordinates']['unchanged_after_insertion']
    assert projection['saved_train_coordinates']['shape'] == [fit['training_size'],projection['dimension']]
    assert projection['insertion_batch_permutation_qualification']['passed']
    assert set(projection['projection_roles']) == set(ROLES)
    roles = {}
    for role in ROLES:
        value = projection['projection_roles'][role]; settings = value['projection']
        assert settings['fixed_reference_unchanged'] and settings['query_parallel']
        assert settings['epochs'] == 100 and settings['query_threads'] == 4
        assert settings['negative_sample_rate'] == fit['parameters']['negative_sample_rate']
        assert settings['seed'] == 42 and value['shape'][1] == projection['dimension']
        assert value['projection_seconds'] > 0 and value['shape'][0] > 0
        roles[role] = dict(rows=value['shape'][0],seconds=value['projection_seconds'],
            seconds_per_row=value['projection_seconds']/value['shape'][0],
            batch=settings['query_batch_size'],epochs=settings['epochs'],
            negative_sample_rate=settings['negative_sample_rate'],threads=settings['query_threads'])
    insertion = sum(v['seconds'] for v in roles.values())
    overhead = projection['elapsed_seconds']-insertion
    assert overhead >= 0
    return dict(projection=bind(projection_path),fit=bind(fit_path),review=bind(review_path),
        training_rows=fit['training_size'],dimension=projection['dimension'],roles=roles,
        insertion_seconds=insertion,runner_elapsed_seconds=projection['elapsed_seconds'],
        runner_overhead_seconds=overhead,resource=projection.get('resource'))


def register():
    qual=read(QUAL); assert qual['status']=='passed' and qual['source']==bind(Path(__file__))
    catalog=ROOT/'registrations/benchmark-density-catalog-v1.json'
    amendments=ROOT/'registrations/benchmark-density-projection-bindings-v1.json'
    projections=read(amendments)['projections']; history={}
    for c in read(catalog)['conditions']:
        if not c['inherited'] or not c['method'].startswith('U'): continue
        path=c['projection']
        if c['key'] in projections:
            b=projections[c['key']]; assert bind(b['path'])==b; path=b['path']
        assert path
        history.setdefault((c['dataset'],c['method']),[]).append(measured(path,c['fit'],c['review']))
    batch_reg=ROOT/'registrations/public-projection-throughput-v2.json'
    revisions={v['original']:v for v in read(batch_reg)['revisions']}
    records=[]
    for (dataset,method),old in sorted(history.items()):
        old.sort(key=lambda v:v['training_rows']); assert old[-1]['training_rows']==2000000
        root=ROOT/'benchmarks'/dataset/'4m'
        search=root/'source-search/search_receipt.json'; sr=read(search)
        assert sr['status']=='complete' and sr['reference_rows']==4000000
        assert set(sr['query_rows'])==set(ROLES)
        assert sr['query_rows']==dict(dev_queries=4096,ref_heldout=1000000,
            projection=4000000 if dataset=='minilm-wikipedia-en' else 8000000)
        original=f'bench4m-{dataset}-{method}-projection'
        revision=revisions.get(original); identifier=revision['successor'] if revision else original
        spec_path=ROOT/'specs'/(identifier+'.job.json'); spec=read(spec_path)
        assert not spec['gpu'] and not spec['is_fit'] and spec['threads']==4
        if revision: assert bind(spec_path)==revision['successor_spec']
        target=root/method/'projection/receipt.json'
        assert str(target) in spec['expected_outputs']
        records.append(dict(dataset=dataset,method=method,historical=old,
            source_search=bind(search),target_rows=sr['query_rows'],target_projection=str(target),
            target_fit=str(root/method/'receipt.json'),target_review=str(root/method/'review.json'),
            target_job_receipt=str(ROOT/'jobs'/identifier/'receipt.json'),target_job_spec=bind(spec_path),
            target_batch=1024 if revision else 128,
            target_batch_audit=revision['per_fit_batch_admission'] if revision else None,
            target_runtime_bound_seconds=spec['seconds'],prospective=not target.exists(),
            target_timing_read_by_registration=False,prediction=predict(old,sr['query_rows'])))
    assert len(records)==17 and sum(len(r['historical']) for r in records)==33
    assert sum(r['prospective'] for r in records)==16
    immutable(REG,dict(status='registered',records=records,interpretation=INTERPRETATION,
        historical_catalog=bind(catalog),projection_amendments=bind(amendments),
        batch_change_registration=bind(batch_reg),qualification=bind(QUAL),
        source=bind(Path(__file__)),protected_roles_opened=False,registered_utc=now()))
    for row in records:
        identifier='benchmark-projection-cost-'+row['dataset']+'-'+row['method']
        output=ROOT/'reports/benchmark-projection-cost-scaling'/(row['dataset']+'-'+row['method']+'.json')
        job(identifier,[PYTHON,'-m',MODULE+'.benchmark_projection_costs_v2','check',row['dataset'],row['method']],
            seconds=120,threads=1,memory=2,disk=.01,outputs=[output],priority=90,
            dependencies=[REG,row['target_projection'],row['target_review'],row['target_job_receipt']])
        validate(read(ROOT/'specs'/(identifier+'.job.json')),read(ROOT/'campaign.json'))
    print(json.dumps(dict(conditions=len(records),prospective=16,
        summed_insertion_work_hours={kind:sum(r['prediction']['insertion_seconds'].get(kind,
            r['prediction']['insertion_seconds']['constant_per_row_seconds']) for r in records)/3600
            for kind in ['constant_per_row_seconds','two_support_power_seconds']},
        interpretation='Work sum, not scheduled makespan; no unobserved batch1024 speedup assumed.')))


def check(dataset,method):
    reg=read(REG); assert reg['source']==bind(Path(__file__))
    row=next(r for r in reg['records'] if (r['dataset'],r['method'])==(dataset,method))
    observed=measured(row['target_projection'],row['target_fit'],row['target_review'])
    execution=read(row['target_job_receipt'])
    assert execution['status']=='complete' and execution['returncode']==0
    assert bind(row['target_job_spec']['path'])==row['target_job_spec']
    assert execution['spec_sha256']==hashlib.sha256(json.dumps(read(row['target_job_spec']['path']),sort_keys=True).encode()).hexdigest()
    assert {r:v['rows'] for r,v in observed['roles'].items()}==row['target_rows']
    assert all(v['batch']==row['target_batch'] for v in observed['roles'].values())
    assert execution['wall_seconds']>=observed['runner_elapsed_seconds']
    witness=None
    if row['target_batch_audit']:
        audit=read(row['target_batch_audit'])
        assert audit['status']=='passed' and audit['first1024_queries_old_new_reversed_and_single_bitwise']
        assert audit['fit']==observed['fit'] and audit['new_batch']==row['target_batch']
        witness=dict(receipt=bind(row['target_batch_audit']),seconds=audit['preflight_wall_seconds'])
    before=datetime.fromisoformat(execution['started_utc'])>datetime.fromisoformat(reg['registered_utc'])
    if row['prospective']: assert before
    observed.update(scheduler_receipt=bind(row['target_job_receipt']),scheduler_wall_seconds=execution['wall_seconds'],
        scheduler_cpu_seconds=execution['cpu_seconds'],scheduler_peak_rss_bytes=execution['peak_sampled_rss_bytes'],
        batch_witness=witness,scheduler_minus_runner_seconds=execution['wall_seconds']-observed['runner_elapsed_seconds'])
    last=row['historical'][-1]
    output=dict(status='complete',dataset=dataset,method=method,forecast=bind(REG),
        prospective=row['prospective'] and before,observed=observed,
        insertion_forecast_errors={k:dict(predicted_seconds=v,actual_over_predicted=observed['insertion_seconds']/v,
            actual_minus_predicted_seconds=observed['insertion_seconds']-v) for k,v in row['prediction']['insertion_seconds'].items()},
        observed_role_seconds_per_row_ratios={r:observed['roles'][r]['seconds_per_row']/last['roles'][r]['seconds_per_row'] for r in ROLES},
        batch_changed=any(last['roles'][r]['batch']!=observed['roles'][r]['batch'] for r in ROLES),
        interpretation=INTERPRETATION,source=bind(Path(__file__)),completed_utc=now())
    immutable(ROOT/'reports/benchmark-projection-cost-scaling'/(dataset+'-'+method+'.json'),output)
    print(json.dumps(dict(dataset=dataset,method=method,prospective=output['prospective'],
        insertion_seconds=observed['insertion_seconds'],scheduler_wall_seconds=execution['wall_seconds'])))


def render():
    reg=read(REG); assert reg['source']==bind(Path(__file__))
    rows=[]; lines=['# Canonical insertion costs','',INTERPRETATION,'',
        'Sixteen forecasts were registered before their projection jobs began. Fineweb U2-d was already observed and is retrospective.',
        '', '| Dataset | Method | Inserted rows | Batch | Constant cost minutes | Support-power minutes | Observed insertion minutes | Scheduler minutes |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in reg['records']:
        path=ROOT/'reports/benchmark-projection-cost-scaling'/(r['dataset']+'-'+r['method']+'.json')
        result=read(path) if path.exists() else None
        if result: assert result['forecast']==bind(REG) and result['status']=='complete'
        pred=r['prediction']['insertion_seconds']; obs=result['observed'] if result else {}
        row=dict(dataset=r['dataset'],method=r['method'],target_rows=sum(r['target_rows'].values()),
            target_batch=r['target_batch'],prospective=r['prospective'],status='complete' if result else 'pending',
            constant_per_row_seconds=pred['constant_per_row_seconds'],two_support_power_seconds=pred.get('two_support_power_seconds'),
            observed_insertion_seconds=obs.get('insertion_seconds'),runner_elapsed_seconds=obs.get('runner_elapsed_seconds'),
            scheduler_wall_seconds=obs.get('scheduler_wall_seconds'),scheduler_cpu_seconds=obs.get('scheduler_cpu_seconds'),
            witness_seconds=(obs.get('batch_witness') or {}).get('seconds'),
            report_path=str(path),projection_path=r['target_projection'])
        rows.append(row)
        minutes=lambda v:'pending' if v is None else f'{v/60:.2f}'
        power=minutes(row['two_support_power_seconds']) if len(r['historical'])==2 else 'unavailable'
        lines.append(f"| {r['dataset']} | {r['method']} | {row['target_rows']:,} | {r['target_batch']} | {minutes(row['constant_per_row_seconds'])} | {power} | {minutes(row['observed_insertion_seconds'])} | {minutes(row['scheduler_wall_seconds'])} |")
    lines += ['', 'The Wikipedia workload retains its valid 4M projection role; it does not synthesize the unavailable 8M role. All other targets insert 8M projection rows, plus 1M heldout references and 4,096 development queries.',
        '', 'Historical support sizes are 524,288 and 2M, except OpenAlex U3-d, which has only a 2M antecedent. A missing two-support forecast remains unavailable. [Machine-readable table](benchmark-projection-costs.csv).','']
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    report=ROOT/'reports/benchmark-projection-costs'/(stamp+'.json')
    immutable(report,dict(status='complete',forecast=bind(REG),records=rows,observed_utc=now()))
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    csv_path=ROOT/'delivery/benchmark-projection-costs.csv';csv_path.write_text(stream.getvalue())
    doc=ROOT/'delivery/benchmark-projection-costs.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/benchmark-projection-costs-latest.json',dict(report=bind(report),csv=bind(csv_path),document=bind(doc)))
    print(json.dumps(dict(conditions=len(rows),complete=sum(r['status']=='complete' for r in rows))))


if __name__=='__main__':
    {'qualify':qualify,'register':register,'check':check,'render':render}[sys.argv[1]](*sys.argv[2:])
