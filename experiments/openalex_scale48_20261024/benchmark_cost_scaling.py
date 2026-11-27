"""Corrected fit-cost scaling, separate from projection and shared preparation."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import math
import sys


REG=ROOT/'registrations/benchmark-fit-cost-forecast-v1.json'


def measured(fit_path,review_path):
    fp=Path(fit_path);rp=Path(review_path);fit=read(fp);review=read(rp)
    assert fit['status']=='complete' and review['status']=='passed' and not review['failures']
    assert review['fit_receipt']==bind(fp)
    jb=review.get('job_receipt',review.get('scheduler_receipt'));assert bind(jb['path'])==jb
    execution=read(jb['path']);assert execution['status']=='complete' and execution['returncode']==0
    result=dict(fit=bind(fp),review=bind(rp),job=jb,reported_fit_seconds=fit['fit_seconds'],
        reported_elapsed_seconds=fit['elapsed_seconds'],scheduler_wall_seconds=execution['wall_seconds'],
        scheduler_cpu_seconds=execution['cpu_seconds'],scheduler_gpu_stage_seconds=execution.get('gpu_stage_seconds'),
        scheduler_peak_rss_bytes=execution['peak_sampled_rss_bytes'],scheduler_peak_vram_bytes=execution['peak_sampled_vram_bytes'])
    assert result['reported_fit_seconds']>0
    if 'binding' in fit:
        result.update(method_family='neural',training_rows=fit['binding']['train_rows'],dimension=fit['binding']['dimension'],
            updates=fit['realized_positive_lr_updates'],actual_positive_pairs=fit['actual_positive_pairs'],
            fuzzy_directed_edges=fit['binding']['edge_count'],recipe=fit['binding']['recipe'],
            fit_seconds_per_update=fit['fit_seconds']/fit['realized_positive_lr_updates'])
    else:
        result.update(method_family='umap',training_rows=fit['training_size'],dimension=fit['parameters']['dimension'],
            effective_epochs=review['effective_epochs'],negative_sample_rate=review['negative_sample_rate'],
            fuzzy_directed_edges=review['fuzzy_directed_edges'],recipe=fit['parameters'],
            nominal_fuzzy_edge_epochs=review['effective_epochs']*review['fuzzy_directed_edges'])
    return result


def forecast():
    catalog=ROOT/'registrations/benchmark-density-catalog-v1.json';history={}
    for c in read(catalog)['conditions']:
        if not c['inherited']:continue
        history.setdefault((c['dataset'],c['method']),[]).append(measured(c['fit'],c['review']))
    records=[]
    for (dataset,method),old in sorted(history.items()):
        old.sort(key=lambda r:r['training_rows']);assert old[-1]['training_rows']==2000000
        last=old[-1];predictions={'linear_N':2*last['reported_fit_seconds']};exponent=None
        if len(old)==2:
            assert old[0]['training_rows']==524288
            exponent=math.log(last['reported_fit_seconds']/old[0]['reported_fit_seconds'])/math.log(2000000/524288)
            predictions['two_point_power']=last['reported_fit_seconds']*2**exponent
        directory=ROOT/'benchmarks'/dataset/'4m'/method
        fp=directory/('fit_receipt.json' if method.startswith('N') else 'receipt.json');review=directory/'review.json'
        if dataset=='openalex-denseon' and method=='N2':
            fp=RANK/'correction/oa-4000000-N2-common-v3/fit_receipt.json'
            review=RANK/'reports/oa-4000000-N2-common-v3-review.json'
        records.append(dict(dataset=dataset,method=method,historical=old,target_fit=str(fp),target_review=str(review),
            prospective=not fp.exists(),target_cost_read_by_forecast=False,
            predictions_fit_seconds=predictions,two_point_power_exponent=exponent))
    assert len(records)==26
    immutable(REG,dict(status='registered',records=records,historical_catalog=bind(catalog),
        measured_quantity='Receipt reported fit_seconds. Neural updates andUMAPfit include different computational stages;comparewithinmethod beforecomparingfamilies.',
        old_openalex_cost_catalog_used=False,
        correction='Read every historical cost from the accepted current fit andits independent review. InparticularOpenAlexN2/N3 use correctedcommon-v3 receipts;obsoleteOpenAlexnumbers in the old resource CSV are not reused.',
        interpretation='LinearN andtwo-pointpower forecasts are descriptive model alternatives,not universal complexity laws. Hardware contention,graphdegree,initialization,precision andwork exposure affectruntime. No uncertainty interval is inferred from two timings. Graph,gather,source search,projection,verification andquery-time costs remain separate.',
        dino_graph_backend_note='FullDINO4M uses the separately quality-gated sharded construction;its graphandfit-cost scaling cannot be attributed solely toN.',
        source=bind(Path(__file__)),registered_utc=now()))
    for r in records:
        identifier='benchmark-fit-cost-'+r['dataset']+'-'+r['method'];out=ROOT/'reports/benchmark-fit-cost-scaling'/(r['dataset']+'-'+r['method']+'.json')
        job(identifier,[PYTHON,'-m',MODULE+'.benchmark_cost_scaling','check',r['dataset'],r['method']],
            seconds=120,threads=1,memory=2,disk=.01,outputs=[out],dependencies=[REG,r['target_fit'],r['target_review']],priority=90)
        validate(read(ROOT/'specs'/(identifier+'.job.json')),read(ROOT/'campaign.json'))
    summary={family:{kind:sum(r['predictions_fit_seconds'].get(kind,r['predictions_fit_seconds']['linear_N'])
                            for r in records if r['method'].startswith(family))/3600
                     for kind in ['linear_N','two_point_power']} for family in ['N','U']}
    print(json.dumps(dict(forecasts=len(records),prospective=sum(r['prospective'] for r in records),
                          total_predicted_fit_hours_by_family=summary,
                          warning='Summed work,not scheduled makespan;shared preparation andprojectionexcluded.')),flush=True)


def check(dataset,method):
    forecast=read(REG);r=next(x for x in forecast['records'] if x['dataset']==dataset and x['method']==method)
    observed=measured(r['target_fit'],r['target_review']);assert observed['training_rows']==4000000
    actual=observed['reported_fit_seconds'];previous=r['historical'][-1]
    ratio=actual/previous['reported_fit_seconds'];slope=math.log(ratio)/math.log(2)
    completed=read(r['target_fit'])['completed_utc']
    before=not r['prospective'] or datetime.fromisoformat(completed.replace('Z','+00:00'))>datetime.fromisoformat(forecast['registered_utc'])
    prospective=bool(r['prospective'] and before)
    errors={k:dict(predicted_fit_seconds=v,actual_minus_predicted_seconds=actual-v,actual_over_predicted=actual/v)
            for k,v in r['predictions_fit_seconds'].items()}
    exposure=None
    if observed['method_family']=='neural':
        exposure=dict(update_ratio=observed['updates']/previous['updates'],
            fit_seconds_per_update_ratio=observed['fit_seconds_per_update']/previous['fit_seconds_per_update'],
            interpretation='Measured total training time perupdate;not a fixed-work quality experiment.')
    else:
        exposure=dict(nominal_fuzzy_edge_epoch_ratio=observed['nominal_fuzzy_edge_epochs']/previous['nominal_fuzzy_edge_epochs'],
            negative_sample_rate_unchanged=observed['negative_sample_rate']==previous['negative_sample_rate'],
            interpretation='Nominal edge-epochs,not executed positive ornegative samples. Thefit timer also includes spectral initialization.')
    write(ROOT/'reports/benchmark-fit-cost-scaling'/(dataset+'-'+method+'.json'),dict(status='complete',
        dataset=dataset,method=method,forecast=bind(REG),prospective=prospective,
        originally_marked_prospective=r['prospective'],completion_time_checked_against_forecast=True,
        historical=r['historical'],observed=observed,forecast_errors=errors,
        observed_2m_to_4m_fit_time_ratio=ratio,observed_adjacent_log_slope=slope,work_exposure=exposure,
        interpretation=forecast['interpretation'],source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':
    {'forecast':forecast,'check':check}[sys.argv[1]](*sys.argv[2:])
