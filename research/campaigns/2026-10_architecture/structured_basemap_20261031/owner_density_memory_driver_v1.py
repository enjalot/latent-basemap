"""Fresh-process density resident-memory observations on unchanged saved maps."""
from pathlib import Path
import sys
import subprocess
import time
from .durable_common import bind, read, write, PYTHON, MODULE

def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);start=time.monotonic();results={}
    for tier in (1000000,4000000):
        for arm in ('H3','H4'):
            name=f'{arm}-{tier}';case=dict(spec,case_only=name,output=str(out/'retained'/name));case_path=out/'retained'/(name+'-spec.json');write(case_path,case)
            with (out/'retained'/(name+'.log')).open('w') as log:
                subprocess.run([PYTHON,'-B','-m',MODULE+'.owner_density_payload_memory_v1',str(case_path)],stdout=log,stderr=subprocess.STDOUT,check=True)
            results[name]=bind(Path(case['output'])/'result.json');write(out/'progress.json',dict(completed=list(results)))
    write(out/'result.json',dict(status='complete',result=dict(cases=results,scientific=spec['scientific'],historical_peak_reconstruction=False,scope='Fresh numerical process per original H3/H4 x1M/4M case; unchanged models/truth/six-budgetsearch. Actual RSS/host highwater, loaded index/metadata/family dictionaries, temporary serialization and current retained bytes. No new quality contrast or retraining. Inherited projection/training peaks not retrospectively inferred.'),elapsed_seconds=time.monotonic()-start))

if __name__=='__main__':main(sys.argv[1])
