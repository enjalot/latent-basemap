"""JSON task entry point; all campaign paths are supplied by the caller."""
from pathlib import Path
import sys,time
from .io import read,write,setup,bind

def main():
    spec=read(sys.argv[1]);root=Path(spec['root']);roster=read(spec['roster']);tick=time.monotonic()
    if spec.get('gpu',False):raise RuntimeError('GPU operations have not been admitted in this release')
    setup(False)
    from . import measurement,reports,verification,projection,trials,forecast
    module=forecast if spec['operation']=='cost_report' else (trials if spec['operation'] in ['score_fit','verify_fit','verify_pairs','verify_target','trial_report'] else (projection if spec['operation']=='prepare_target' else (reports if spec['operation']=='measurement_report' else (verification if spec['operation'] in ['verify_measurement','authenticate_measurement'] else measurement))))
    getattr(module,spec['operation'])(root,roster,spec)
    write(root/'results'/f'{spec["id"]}.json',dict(status='complete',wall_seconds=time.monotonic()-tick,spec=spec,source=bind(__file__)))
if __name__=='__main__':main()
