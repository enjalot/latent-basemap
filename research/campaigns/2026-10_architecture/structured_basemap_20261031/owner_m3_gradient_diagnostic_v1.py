"""One bounded same-input numerical failure census; no changed candidate."""
from pathlib import Path
import sys
import time
import traceback
from .durable_common import checked, read, write, bind


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    from .owner_m3_fast_cost_v3 import configure
    configure(out)
    start=time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        from .m3_fast_qualification_diagnostic_v1 import full_model_cases, detached_field_case
        np,torch,guard=environment(spec)
        source=read(spec['source_result'])['result']['datasets']
        results={}
        for dataset in ('openalex','monet'):
            t=time.monotonic()
            records=full_model_cases(source[dataset],torch.device('cuda:0'))
            write(out/'retained'/(dataset+'-full-model.json'),records)
            failures={name:{key:value for key,value in modes['candidate32'].items() if not value['passed']}
                      for name,modes in records.items()}
            results[dataset]=dict(full_models=bind(out/'retained'/(dataset+'-full-model.json')),
                failed_candidate_tensors=failures,seconds=time.monotonic()-t)
            write(out/'progress.json',dict(completed=list(results),results=results))
            field=detached_field_case(source[dataset],torch.device('cuda:0'))
            write(out/'retained'/(dataset+'-field.json'),field)
            results[dataset]['field']=bind(out/'retained'/(dataset+'-field.json'))
        write(out/'result.json',dict(status='complete',result=dict(datasets=results,
            candidate_unchanged=True,production_authorized=False,scope='All original same-input tensor errors preserved. Complete diagnostic execution does not waive failed gates or authorize training.'),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
