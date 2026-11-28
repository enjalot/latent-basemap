"""Paired utility differences between complete reusable mapping recipes."""
from .common import *
from .jobs import spec,enqueue
from . import contrasts,profiles,native_insertion
import sys,time

REG=ROOT/'registrations/U1-native-recipe-contrasts-v1.json'


def register():
    assert not REG.exists();files=[__file__,contrasts.__file__,profiles.__file__,native_insertion.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U1-native-recipe-contrasts-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in files],
        hypothesis='A fitted native layout plus qualified source search and frozen insertion may trade retrieval utility against substantially cheaper fitting and larger retained source state. Compare complete declared recipes, without attributing differences to architecture alone.',
        exposure='MONET native and neural endpoint means and fitted/unseen gaps are exposed; OpenAlex native insertion is blocked by a failed reload gate. This exploratory contrast roster is frozen before any paired recipe intervals.',
        roster='Both spaces; nativeA1M/200epochs/seed42 minus each A1M neural width1024/2048 at650874 successful updates. Identical clean1M reference truth and all existing dev, calibration, fittedA/B/C and dense-dev query roles. Four pairwise comparisons, no selected winner.',
        inference='Reuse the frozen paired-contrast implementation: exact query/role/truth/budget alignment,2000 family resamples seed271028; mean recall and zero fractions at all six budgets, mean inverse requirements, source-distance excess, map-neighbor and query-failure agreement. Retain every endpoint tail/coverage/density profile and complete recipe cost. No new profile or fit.',
        identifiability='Native fits scored A members directly and inserts unseen records; neural coordinates all come from a reusable network. Work, sampler range and adaptive force policy differ. These are recipe utility/cost comparisons, not matched optimization or a pure architecture intervention. Conditional query intervals do not estimate fit/draw variation or simultaneous coverage.',
        resources=dict(jobs=4,each_seconds=600,threads=2,memory_gib=4,disk_gib=.01,max_cpu_core_hours_with_controllers=2,new_gpu_hours=0),
        stopping='Only qualified complete profiles can be consumed; failed source/reload/insertion gates retain the affected block as unresolved. No altered gates, data roles, fitting, automatic retry or promotion.'))
    for ds in ['monet','openalex']:
        for width in [1024,2048]:
            paths=[contrasts.score_path(ds,1000000,width,650874,'clean',1000000),ROOT/'native-scores'/f'{ds}-A1M-s42-clean1M.json']
            enqueue(spec(f'19zz-native-recipe-{ds}-w{width}',MODULE+'.native_recipe_contrasts',['run',ds,width],threads=2,memory=4,seconds=600,disk=.01,
                outputs=[ROOT/'contrasts'/f'native-minus-neural-{ds}-w{width}-v1.json'],card='U1',experiment='UC-U1-native-recipe-contrasts-v1',registration=REG,sources=files),[dict(path=str(p),status='complete') for p in paths])
    immutable(ROOT/'accounting/native-recipe-contrast-preparation-v1.json',dict(id='native-recipe-contrast-preparation-v1',category='preparation',card='U1',cpu_seconds=30,gpu_stage_seconds=0,created_utc=now()))


def run(ds,width):
    start=time.monotonic();width=int(width);reg=read(REG)
    for b in reg['sources']:checked(b)
    paths=[contrasts.score_path(ds,1000000,width,650874,'clean',1000000),ROOT/'native-scores'/f'{ds}-A1M-s42-clean1M.json']
    result=contrasts.compare(ds,paths,{'native_recipe_minus_neural':[-1,1]})
    immutable(ROOT/'contrasts'/f'native-minus-neural-{ds}-w{width}-v1.json',dict(status='complete',experiment_id='UC-U1-native-recipe-contrasts-v1',registration=bind(REG),dataset=ds,width=width,
        question='Complete reusable native mapping recipe minus A1M neural recipe.',**result,validity='Exact paired IDs, source truth, roles and budgets passed.',mechanism='Work, sampler and fitting/insertion recipes differ; architecture is not isolated.',utility='Paired full-profile mean effects plus endpoint tails and complete source/index/layout/model costs.',promotion='Not assessed.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
