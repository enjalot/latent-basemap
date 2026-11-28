from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from .map_tissue_mass_v2 import output
import sys


def run(tag='initial'):
    qual=ROOT/'reports/map-tissue-mass-qualification-v2.json';jid='map-tissue-mass-qualification-v2'
    job(jid,[PYTHON,'-m',MODULE+'.map_tissue_mass_v2','qualify'],seconds=120,threads=1,memory=2,disk=.01,outputs=[qual],priority=26)
    paths=set();jobs=[jid]
    for p in (ROOT/'queue').glob('*.json'):
        item=read(p)
        if (ROOT/'queue-cancelled'/(item['id']+'.json')).exists():continue
        spec=read(item['job']['path'])
        if MODULE+'.map_tissue' in spec['argv'] and spec['argv'][3:4]==['run']:
            paths.update(spec['expected_outputs'])
    for p in sorted(paths):
        jid='map-tissue-mass-'+hashlib.sha256(p.encode()).hexdigest()[:20];jobs.append(jid)
        job(jid,[PYTHON,'-m',MODULE+'.map_tissue_mass_v2','run',p],seconds=300,threads=2,memory=4,disk=.01,
            outputs=[output(p)],dependencies=[p,qual],priority=98)
    for jid in jobs:validate(read(ROOT/'specs'/(jid+'.job.json')),read(ROOT/'campaign.json'))
    immutable(ROOT/'registrations'/('map-tissue-mass-v2-'+tag+'.json'),dict(status='registered',
        previous_reports=sorted(paths),qualification=str(qual),core=bind(Path(__file__).with_name('map_tissue_mass_v2.py')),
        policy='Preserve historical outputs,add FP64edge-clipping results on the sameextent/grids andstrictpeakfraction;report recoveredmass andscorechanges. Three-dimensional outputs already enforce mass conservation andpass through withverification.',
        no_fits_or_retrieval_scores_changed=True,source=bind(Path(__file__)),registered_utc=now()))
    print('Mass-conserving fog audit queued',len(paths),flush=True)


if __name__=='__main__':run(*sys.argv[1:])
