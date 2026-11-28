from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from .density_matched_scaling import COUNTS,ARMS,REG,WORK
from .reference_scaling import score_path
from .public_source import Source
import numpy as np


def run():
    WORK.mkdir(exist_ok=True)
    anchors=np.sort(np.random.default_rng(20261024).choice(1000000,1024,replace=False)).astype(np.int64)
    source=Source('openalex-denseon');ids=source.arrays('proj_8m')[1][anchors];source.close()
    for name,values in [('anchor_rows.npy',anchors),('anchor_ids.npy',ids)]:
        path=WORK/name;assert not path.exists();np.save(path,values)
    fits={str(n):{arm:str(ROOT/'fits'/score_path(n,arm).parts[-4]/'fit.json') for arm in ARMS} for n in COUNTS}
    # score_path ends fit-name/query-method/panel/summary.json.
    assert all('fixed512' in p for cells in fits.values() for p in cells.values())
    qual=ROOT/'reports/nested-density-matched-qualification-v1.json'
    immutable(REG,dict(status='registered',reference_counts=COUNTS,arms=ARMS,fits=fits,
        anchor_rows=bind(WORK/'anchor_rows.npy'),anchor_ids=bind(WORK/'anchor_ids.npy'),
        population='1024uniformly sampled reference rows from the first1Mprojection prefix,followed at every larger reference count.',
        eligibility='Common source-only intersection acrossall four scales for each registered epsilon;no map-dependent filtering orpool truncation.',
        epsilons=[0.,.0001,.001,.01],primary_epsilon=.001,bootstrap_draws=2000,seed=20261024,
        role_manifest=source.record['role_manifest'],qualification=str(qual),
        numerical_core=bind(Path(__file__).with_name('density_matched_scaling.py')),
        metric_core=bind(REPO/'experiments/metrics/density_v3.py'),
        interpretation='Additive matched-anchor scaling diagnostic. Whole-universe density-v3 remains primary. No model selection thresholds change;four-point radius fits are descriptive.',
        source=bind(Path(__file__)),registered_utc=now()))
    jobs=[];dependencies=[]
    def add(identifier,argv,**kwargs):
        job(identifier,argv,**kwargs);jobs.append(identifier)
    add('nested-density-matched-qualify',[PYTHON,'-m',MODULE+'.density_matched_scaling','qualify'],
        seconds=180,threads=1,memory=3,disk=.01,outputs=[qual],priority=27)
    for n in COUNTS:
        tag=str(n//1000000)+'m';out=WORK/str(n)/'source.json';dependencies.append(out)
        add('nested-density-matched-source-'+tag,[PYTHON,'-m',MODULE+'.density_matched_scaling','source',n],
            seconds=1800,threads=8,memory=12,disk=.01,outputs=[out],dependencies=[qual],priority=90)
        for arm in ARMS:
            out=WORK/str(n)/(arm+'.json');dependencies.append(out)
            add('nested-density-matched-map-'+tag+'-'+arm,[PYTHON,'-m',MODULE+'.density_matched_scaling','map',n,arm],
                seconds=300,threads=4,memory=6,disk=.01,outputs=[out],dependencies=[qual,fits[str(n)][arm]],priority=91)
    out=ROOT/'reports/nested-density-matched-anchors-v1.json'
    add('nested-density-matched-readout',[PYTHON,'-m',MODULE+'.density_matched_scaling','readout'],
        seconds=300,threads=2,memory=4,disk=.02,outputs=[out],dependencies=dependencies,priority=91)
    for jid in jobs:validate(read(ROOT/'specs'/(jid+'.job.json')),read(ROOT/'campaign.json'))
    print('Matched1024-anchor density scaling diagnostic staged',len(jobs),flush=True)


if __name__=='__main__':run()
