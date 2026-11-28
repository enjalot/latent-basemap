"""Freeze the density hypothesis before observing its large-reference results."""
from .common import *
from .launch_round18 import PARENT, PILOT, scorepath, queue_job


def run():
    arms=['count4','mix4_15']
    names=[PARENT+f'-densityfermi-{arm}-t01-r1-u8192-s42' for arm in arms]
    rp=ROOT/'registrations/round26-v1.json'
    immutable(rp,dict(status='registered',created_utc=now(),parent=PARENT,arms=arms,
        question='Does optimizing training neighborhoods for denser reference populations improve independent insertion at8M?',
        basis=[bind(ROOT/'registrations/round18-full-dose-selection-v1.json'),bind(ROOT/'reports/round18-large-0-scale-comparison-v1.json')],
        unusual_idea=dict(name='Reference-density scaling of a particle occupancy surrogate, with a multiscale mixture control',
            sources=['https://arxiv.org/abs/2308.15513','https://www.sciencedirect.com/science/article/pii/S0925231215003641','https://docs.onetep.org/onetep_edft_documentation.html'],
            adaptation='Hypothesis:8M reference density is four times2M support, motivating15*2/8 roundedto4 training neighbors. Neither a theorem nor a reproduction of multiscaleSNE.'),
        parameters='Same original teacher, owner bounds, near64+source15+32weighted far candidates, .1temperature, radius1, .01movement penalty,8192Adam.02cosine updates. count4usesfirst4sourcepositives/count4;mix4_15averages separately normalized source4/count4 andsource15/count15 losses.',
        evaluation='Fixed4096 fitted diagnostic, unseen1M and unseen8M references. All arms are scored at8M regardless of1M direction because reference-density transfer is the hypothesis. Global source15 evaluation denominator and exact truth unchanged.',
        continuation_gate='Only consider a further dose when8M B15 paired lower>0 and B250/B2000 lower>=-.02/-.03 versus unchangedteacher; disclose1M tradeoffs. Original fixed15 full-dose stop remains binding.',
        protected_roles_opened=False))
    immutable(ROOT/'registrations/training-support-probe-density-v1.json',dict(status='registered',
        created_utc=now(),teachers=names,preparation=bind(ROOT/'data/training-probe/complete.json'),
        methods=['fitted','mean1','mean15'],interpretation='Same exposed fitted-node diagnostic; no new unseen confirmation.'))
    qualification=ROOT/'reports/round26-density-loss-qualification-v1.json'
    queue_job('r26-qualification','density_fermi_loss',[],qualification,priority=12,gpu=True,seconds=120,threads=2,memory=4,disk=.001)
    for i,(arm,name) in enumerate(zip(arms,names)):
        fit=ROOT/'fits'/name/'fit.json'
        queue_job(f'r26-fit-{i}','scale_density_fermi',[PARENT,arm,8192,42],fit,[qualification],priority=34,
            gpu=True,fit=True,seconds=900,threads=4,memory=24,disk=.06)
        prep=ROOT/'data/training-probe/complete.json'
        queue_job(f'r26-probe-{i}','training_probe_density',[name],ROOT/'reports/training-probe'/name/'summary.json',
            [fit,prep],priority=18,gpu=True,seconds=900,threads=4,memory=16,disk=.045)
    for i,name in enumerate(names+[PILOT]):
        fit=ROOT/'fits'/name/'fit.json'
        folder=ROOT/'placements'/name/'mean1'
        for role,count in [('dev_queries',4096),('ref_heldout',1000000),('proj_8m',8000000)]:
            if name==PILOT and role!='proj_8m':continue
            out=folder/f'{role}.00000000-{count}.json'
            queue_job(f'r26-place-{i}-{role}','scale_place_v2',[name,'mean1',role,0,count],out,[fit],priority=34,
                seconds=900,threads=2,memory=12,disk=.08)
        for panel,role,count in [('heldout-1000000','ref_heldout',1000000),('projection-8000000','proj_8m',8000000)]:
            if name==PILOT and role=='ref_heldout':continue
            queue_job(f'r26-score-{i}-{role}','scale_score_gpu',[name,'mean1',panel],scorepath(name,'mean1',panel),
                [folder/'dev_queries.00000000-4096.json',folder/f'{role}.00000000-{count}.json'],priority=16,
                gpu=True,seconds=600,threads=4,memory=14,disk=.025)
    for j,panel in enumerate(['heldout-1000000','projection-8000000']):
        tag=f'round26-density-{j}'
        candidates={arm:str(scorepath(name,'mean1',panel))for arm,name in zip(arms,names)}
        controls={label:str(scorepath(name,'mean1',panel))for label,name in [('original',PARENT),('count15',PILOT)]}
        immutable(ROOT/'registrations'/f'{tag}-scale-comparison-v1.json',dict(status='registered',created_utc=now(),candidates=candidates,controls=controls))
        queue_job(tag+'-comparison','scale_readout',[tag],ROOT/'reports'/f'{tag}-scale-comparison-v1.json',
            list(candidates.values())+list(controls.values()),priority=20,seconds=180,threads=2,memory=4,disk=.01)
    tag='round26-density'
    immutable(ROOT/'registrations'/f'{tag}-probe-comparison-v1.json',dict(status='registered',created_utc=now(),control=PARENT,candidates=names))
    queue_job(tag+'-probe-comparison','probe_readout',[tag],ROOT/'reports'/f'{tag}-probe-comparison-v1.json',
        [ROOT/'reports/training-probe'/name/'summary.json' for name in names+[PARENT]],
        priority=20,seconds=180,threads=2,memory=4,disk=.01)
    print('ROUND26 REGISTERED',now(),flush=True)


if __name__=='__main__':run()
