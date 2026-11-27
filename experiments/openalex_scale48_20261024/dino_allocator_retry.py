"""Resource-only restart of the failed canonical full-dimensional DINO fit."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import ast
import inspect
import shutil
import subprocess
import sys

OLD='bench4m-monet-dino-full-N2'
NEW=OLD+'-allocator-v2'
REG=ROOT/'registrations/dino-full-allocator-retry-v1.json'
QUAL=ROOT/'reports/dino-full-allocator-retry-qualification-v1.json'
READY=ROOT/'benchmarks/monet-dino-full/4m/specs/N2.allocator-v2.json'
ARCHIVE=ROOT/'failed-attempts'/OLD
FRACTION=.90


def qualify():
    from experiments.benchmark_20261019 import parametric_fit as runner
    old=read(ROOT/'specs'/(OLD+'.job.json'));original=Path(old['argv'][-1]);spec=read(original)
    out=Path(spec['output_dir']);receipt=read(ROOT/'jobs'/OLD/'receipt.json');failed=read(out/'fit_receipt.json')
    binding=read(out/'fit_binding.json');campaign=read(ROOT/'campaign.json')
    assert receipt['status']==failed['status']=='failed' and 'OutOfMemoryError' in failed['error']
    assert '_refresh_rank_negatives' in failed['traceback'] and '23.52 GiB allowed' in failed['error']
    assert not (out/'complete.json').exists() and not list((out/'checkpoints').glob('*.pt'))
    assert old['argv'][1]==str(Path(runner.__file__)) and old['env']=={}
    assert spec['memory_fraction']==.75 and spec['gpu_resident_data'] is True
    assert spec['checkpoint_every_epochs']>=binding['recipe']['n_epochs']==11
    assert binding['runner_source_sha256']==sha(runner.__file__)
    assert binding['core_source_sha256']==sha(REPO/'basemap/pumap/parametric_umap/core.py')
    recipe=runner.champion_config(4000000,binding['edge_count'],2,1536,seed=42)
    assert recipe==binding['recipe'] and recipe['horizon_updates']==spec['expected_horizon_updates']
    kwargs=dict(recipe['kwargs'],gpu_resident_data=spec['gpu_resident_data'],
        gpu_resident_vram_budget_gb=spec['gpu_resident_vram_budget_gb'])
    assert kwargs==binding['constructor']
    # Verify the resource key has exactly one use: the allocator-limit call.
    tree=ast.parse(inspect.getsource(runner.run))
    hits=[node for node in ast.walk(tree) if isinstance(node,ast.Constant) and node.value=='memory_fraction']
    assert len(hits)==1
    calls=[node for node in ast.walk(tree) if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)
        and node.func.attr=='set_per_process_memory_fraction']
    assert len(calls)==1 and hits[0] in list(ast.walk(calls[0]))
    changed=dict(spec,memory_fraction=FRACTION)
    assert {k for k in spec if spec[k]!=changed[k]}=={'memory_fraction'}
    total_mib=float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.total','--format=csv,noheader,nounits'],text=True).strip())
    total_gib=total_mib/1024
    allowance=total_gib*FRACTION
    assert allowance+1.25<campaign['resources']['vram_cap_gib']==30
    assert allowance>23.52+3*1.50
    rss=receipt['peak_sampled_rss_bytes']/1024**3
    assert rss<19 and 38>2*rss
    disk=read(ROOT/'reports/neural-disk-reservation-qualification-v1.json')
    item=next(x for x in disk['future_output_envelopes'] if x['id']==OLD)
    assert item['output_envelope_bytes']<.5*1024**3
    assert disk['runner']==bind(runner.__file__) and disk['model_core']==bind(REPO/'basemap/pumap/parametric_umap/core.py')
    candidate=dict(old,id=NEW,argv=[*old['argv'][:-1],str(READY)],memory_gib=38,disk_gib=.5)
    validate_job(candidate,campaign)
    immutable(QUAL,dict(status='passed',source=bind(__file__),original_job_spec=bind(ROOT/'specs'/(OLD+'.job.json')),
        original_fit_spec=bind(original),failed_execution=bind(ROOT/'jobs'/OLD/'receipt.json'),
        failed_fit_receipt_sha256=sha(out/'fit_receipt.json'),original_fit_binding=bind(out/'fit_binding.json'),
        runner=bind(runner.__file__),core=bind(REPO/'basemap/pumap/parametric_umap/core.py'),
        revised_fit_spec=changed,revised_job_spec=candidate,fit_spec_changed_fields=['memory_fraction'],
        recipe_constructor_seed_horizon_and_data_roles_unchanged=True,allocator_key_only_used_for_allocation_limit=True,
        gpu_total_reported_gib=total_gib,new_allocator_upper_bound_gib=allowance,
        non_allocator_headroom_gib=1.25,enforced_total_gpu_cap_gib=30,
        failed_peak_rss_gib=rss,new_enforced_host_memory_gib=38,host_headroom_multiple=38/rss,
        host_reservation_rationale='Full input initialization and two complete epochs measured18.31GiB peak.38GiB exceeds twice that peak and retains a hard enforced bound. Allocation limit changes no host data or model dimensions.',
        disk_envelope_qualification=bind(ROOT/'reports/neural-disk-reservation-qualification-v1.json'),
        disk_envelope=item,new_disk_reservation_gib=.5,
        no_checkpoints_exist=True,restart_from_original_seed=True,failed_cost_retained=True,
        no_live_gpu_test_or_numerical_change=True,completed_utc=now()))
    print('Full DINO resource-only restart qualified:',allowance,'GiB allocator,38GiB host,.5GiB disk.',flush=True)


def admit():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(__file__)
    for key in ['original_job_spec','original_fit_spec','failed_execution','original_fit_binding','runner','core','disk_envelope_qualification']:
        assert bind(q[key]['path'])==q[key]
    spec=q['revised_fit_spec'];out=Path(spec['output_dir']);original_review=OLD+'-review'
    assert not (ROOT/'jobs'/original_review/'state.json').exists()
    assert not (ROOT/'jobs'/NEW/'state.json').exists() and not (out/'complete.json').exists()
    assert sha(out/'fit_receipt.json')==q['failed_fit_receipt_sha256']
    ARCHIVE.mkdir(parents=True,exist_ok=True)
    for name in ['fit_receipt.json','fit_binding.json']:
        destination=ARCHIVE/name
        if not destination.exists():shutil.copy2(out/name,destination)
        assert sha(destination)==sha(out/name)
    immutable(READY,spec)
    immutable(REG,dict(status='admitted',source=bind(__file__),qualification=bind(QUAL),
        original_execution=q['failed_execution'],preserved_failed_fit=bind(ARCHIVE/'fit_receipt.json'),
        preserved_fit_binding=bind(ARCHIVE/'fit_binding.json'),new_fit_spec=bind(READY),new_job=NEW,
        restart_not_resume=True,failed_cost_must_remain_in_aggregate=True,
        numerical_recipe_changed=False,checkpoint_policy_changed=False,campaign_caps_unchanged=True,
        resource_failure_is_not_a_quality_outcome=True,registered_utc=now()))
    review=read(ROOT/'specs'/(original_review+'.job.json'));rq=read(ROOT/'queue'/(original_review+'.json'))
    immutable(ROOT/'queue-cancelled'/(original_review+'.json'),dict(reason='Review must bind the completed resource-only restart, not the failed original execution.',successor=NEW+'-review',registration=bind(REG)))
    oldq=read(ROOT/'queue'/(OLD+'.json'));s=q['revised_job_spec']
    job(NEW,s['argv'],gpu=True,fit=True,seconds=s['seconds'],threads=s['threads'],memory=s['memory_gib'],disk=s['disk_gib'],
        outputs=s['expected_outputs'],dependencies=[*oldq['dependencies'],READY,REG,QUAL],priority=oldq['priority'],env=s['env'])
    assert read(ROOT/'specs'/(NEW+'.job.json'))==s
    argv=review['argv'].copy();argv[argv.index('--job')+1]=str(ROOT/'jobs'/NEW/'receipt.json')
    job(NEW+'-review',argv,seconds=review['seconds'],threads=review['threads'],memory=review['memory_gib'],disk=review['disk_gib'],
        outputs=review['expected_outputs'],dependencies=[out/'complete.json',out/'fit_receipt.json',ROOT/'jobs'/NEW/'receipt.json'],priority=rq['priority'])
    print('Admitted',NEW,'with original failed attempt preserved.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
