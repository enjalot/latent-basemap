"""Read-only artifact preflight; does not write the final audit or close the batch."""
from .common import *
from . import audit
import resource
import time
import types


def run():
    initial=resource.getrusage(resource.RUSAGE_SELF);started=time.monotonic()
    target=ROOT/'audits/precloseout-artifact-review-v1.json'
    assert not target.exists()
    def capture(path,value):
        assert Path(path)==ROOT/'reports/final-artifact-audit-v1.json'
        value=dict(value,review_phase='precloseout_only',campaign_closed=False,
                   source=bind(audit.__file__),driver=bind(__file__),
                   final_audit_still_required_at_closeout=True)
        immutable(target,value)
    function=types.FunctionType(audit.run.__code__,dict(audit.__dict__,immutable=capture),audit.run.__name__)
    try:
        result=function()
        print(json.dumps({k:result[k] for k in ['status','job_specs','bindings_checked','declared_unavailable_bindings','failures']},indent=2))
    finally:
        usage=resource.getrusage(resource.RUSAGE_SELF)
        immutable(ROOT/'accounting/precloseout-review-v1.json',dict(id='precloseout-review-v1',category='preparation',card='shared',
            cpu_seconds=usage.ru_utime+usage.ru_stime-initial.ru_utime-initial.ru_stime+.1,
            gpu_stage_seconds=0,wall_seconds=time.monotonic()-started,updated_utc=now(),
            purpose='Read-only artifact preflight before final closeout; no protected outcome or new scientific computation.'))


if __name__=='__main__':run()
