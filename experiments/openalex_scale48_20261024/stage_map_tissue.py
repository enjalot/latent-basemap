from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from .map_tissue import output


def run():
    qual=ROOT/'reports/map-tissue-qualification-v1.json'
    jobs=['map-tissue-qualification-v1']
    job(jobs[0],[PYTHON,'-m',MODULE+'.map_tissue','qualify'],seconds=180,threads=1,memory=3,disk=.01,outputs=[qual],priority=26)
    paths=set()
    for p in (ROOT/'queue').glob('*.json'):
        item=read(p)
        if (ROOT/'queue-cancelled'/(item['id']+'.json')).exists():continue
        spec=read(item['job']['path'])
        if MODULE+'.density_map' in spec['argv']:paths.update(spec['expected_outputs'])
    rp=ROOT/'registrations/map-tissue-v1.json'
    immutable(rp,dict(status='registered',density_reports=sorted(paths),qualification=str(qual),
        core=bind(Path(__file__).with_name('map_tissue.py')),legacy_core=bind(REPO/'experiments/metrics/collapse_fog.py'),
        legacy_protocol=bind(REPO/'experiments/metrics/REPORT.md'),
        metrics=['Legacy2D median10th-neighbor radius/globalp90radius times sqrtN',
            'Descriptive3D extension using N^(1/3),separately labeled',
            'Legacy2D fog at256/512/1024bins peraxis andan approximately fixed rows-per-bin grid',
            'Descriptive3D fog at40/64/100bins peraxis andan approximately fixed rows-per-bin grid',
            'Strict positive-integer count availability,legacyflag,peakcount,occupiedmass andresolution diagnostics'],
        policy='Descriptive only. Preserve legacy values;add strict-cutoff validity flag. No old calibrated acceptance bands,protectedarrays ormodel-selection thresholds are imported.',
        limitation='The1%peak-threshold fog statistic is sensitive to exact duplicate masses,gridresolution andorientation. N^(1/d) collapse adjustment is a reference scaling,not a guarantee across nonuniform semantic maps.',
        source=bind(Path(__file__)),registered_utc=now()))
    for p in sorted(paths):
        jid='map-tissue-'+hashlib.sha256(p.encode()).hexdigest()[:20];jobs.append(jid)
        job(jid,[PYTHON,'-m',MODULE+'.map_tissue','run',p],seconds=600,threads=4,memory=6,disk=.01,
            outputs=[output(p)],dependencies=[p,qual],priority=97)
    for jid in jobs:validate(read(ROOT/'specs'/(jid+'.job.json')),read(ROOT/'campaign.json'))
    print('Collapse/fog diagnostics queued',len(paths),flush=True)


if __name__=='__main__':run()
