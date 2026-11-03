"""Independent persistent brief/accounting timer; no numerical work."""
from .common import *
import resource
from .operations import brief


def main():
    state=read(ROOT/'state.json')
    if state['goal_status']!='active':return
    brief(force=True)
    usage=resource.getrusage(resource.RUSAGE_SELF)
    phase='B' if state['phase_b_numerical_authorized'] else 'A'
    write(ROOT/'accounting'/f'brief-{os.getpid()}-{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")}.json',
          dict(phase=phase,cpu_seconds=usage.ru_utime+usage.ru_stime+.1,gpu_stage_seconds=0,
               basis='Measured independent brief-process CPU plus0.1second exit/write margin.',updated_utc=now()))


if __name__=='__main__':main()
