"""Bounded original objective/mechanism cost on initial and saved pilot states."""
from pathlib import Path
import gc
import resource
import sys
import time
import traceback
from .durable_common import bind,checked,read,write


def run(spec,out,np,torch):
    from .owner_m3_fast_cost_v9 import Trial
    from .m3_diagnostics_v1 import objective_audit,mechanism
    from .m3_serving_v1 import load
    from .sources import Source
    from .p1_pipeline_v1 import clamp_known_import_effects
    from .owner_r4_truth_v1 import bundle
    source_records = read(checked(spec['source_result']))['result']['datasets']
    native = read(checked(spec['native_cost']))
    if native['status']!='complete' or not native['result']['complete_six_arm_cost']:
        raise ValueError('Completed original native prerequisites required')
    results = {}
    for dataset in ('openalex','monet'):
        source = Source(dataset);guard,_ = clamp_known_import_effects()
        try:
            reader = source.role('calibration',8192)
            t=time.monotonic();cal=np.array(reader[np.arange(8192)],np.float32,copy=True)
            source_seconds=time.monotonic()-t
            for arm in ('O6','A2','M256'):
                key=dataset+'-'+arm;folder=out/'retained'/key;folder.mkdir()
                write(out/'progress.json',dict(stage='initial-objective-'+key,completed=list(results)))
                t=time.monotonic();trial=Trial(source_records[dataset],arm,dataset,np,torch)
                trial.rank()
                setup_seconds=time.monotonic()-t
                t=time.monotonic();audit=objective_audit(trial,np,torch);torch.cuda.synchronize()
                objective_seconds=time.monotonic()-t
                write(folder/'initial-objective.json',audit)
                del trial;gc.collect();torch.cuda.empty_cache()
                write(out/'progress.json',dict(stage='pilot-mechanism-'+key,completed=list(results)))
                model=load(native['result']['records'][key]['model'],arm)
                t=time.monotonic();observed=mechanism(model,cal,np,torch);torch.cuda.synchronize()
                mechanism_seconds=time.monotonic()-t
                values=observed.pop('arrays');write(folder/'mechanism-arrays.json',bundle(folder/'mechanism-arrays.npz',values))
                write(folder/'mechanism.json',observed)
                results[key]=dict(initial_setup_rank_seconds=setup_seconds,initial_eight_pack_four_scale_seconds=objective_seconds,
                    original8192_mechanism_seconds=mechanism_seconds,calibration_source_seconds=source_seconds,
                    initial_audit=bind(folder/'initial-objective.json'),mechanism=bind(folder/'mechanism.json'),
                    mechanism_arrays=bind(folder/'mechanism-arrays.json'),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    host_process_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
                write(out/'progress.json',dict(stage='complete-'+key,completed=list(results),records=results))
                del model,observed,values
                gc.collect();torch.cuda.empty_cache()
        finally:source.close()
    return dict(records=results,production_authorized=False,scientific_training=False,
        scope='Original initial-weight objective audit and disposable160-update pilot8192-calibration mechanism costs. Saved final-fit mechanism consumers remain mandatory. No candidate development profile or scientific outcome is used to select the horizon.')


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    from .owner_m3_fast_cost_v9 import configure
    configure(out);start=time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        np,torch,guard=environment(spec)
        torch.use_deterministic_algorithms(True,warn_only=False)
        torch._dynamo.config.recompile_limit=64
        torch._dynamo.config.fail_on_recompile_limit_hit=True
        result=run(spec,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
