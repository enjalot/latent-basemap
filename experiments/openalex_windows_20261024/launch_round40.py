"""Register short warm joint refinement and defer any large panel to its gate."""
from .common import *
from .jobs import spec
from .queue import enqueue
from .launch_round18 import queue_job, scorepath, PARENT


def old_job(jid, module, args, output, deps, *, threads, seconds, priority=25):
    p = spec(jid, MODULE+'.'+module, args, outputs=[output], fit='layout' in module,
        seconds=seconds, threads=threads, memory=10, disk=.08)
    v = read(p)
    v['argv'][0] = '/data/latent-basemap/sandbox/hier-relayout-20261017/env/bin/python'
    v['env'] = {'NUMBA_CACHE_DIR': str(ROOT/'cache/numba'), 'PYTHONDONTWRITEBYTECODE': '1'}
    q = p.with_name(p.stem+'-tsne-env.json')
    immutable(q, v)
    enqueue(q, dependencies=deps, priority=priority)


def run():
    child = read(ROOT/'registrations/round37-v1.json')['teacher']
    panels = ['heldout-1000000', 'projection-8000000']
    names = dict(zip(panels, ['joint1m-N2-fixed512-tsne15_heavy-s42', 'joint8m-fixed512-sourcegraph-v1']))
    fit_names = {p: {a: f'joint{n}m-N2-fixed512-{a}250-s42' for a in ['warm', 'density']}
        for p, n in zip(panels, [1, 8])}
    rp = ROOT/'registrations/round40-v1.json'
    immutable(rp, dict(status='registered', created_utc=now(), teacher=child, names=names,
        fit_names=fit_names, panels=panels, arms=['warm', 'density'], workers=dict(zip(panels, [4,16])),
        question='Can normal-phase continuation of a useful existing tile layout recover joint neighbor quality at lower cost than a full restart?',
        basis=[bind(ROOT/'registrations/round37-v1.json'), bind(ROOT/'fits'/names[panels[0]]/'progress.json')],
        condition='Joint transductive reference/query fitting. Every evaluated query participates; never unseen insertion.',
        parameters='Reuse exact joint source graphs and existing source10 initial coordinates. Invert original teacher packing scale and center. Warm arm keeps these units; density arm multiplies centered coordinates by sqrt(new tile population / original training tile population). Both run250 normal updates, exaggeration1, momentum.8, dof.7, same uniform15 affinity and FFT. Same owners, bounds and isotropic final packing.',
        comparison='Both warm arms use equal updates. The cold1000-update comparison is explicitly a quality/cost comparison, not matched compute. All arms reported.',
        unusual_idea=dict(name='Density-aware particle refinement with a warm local equilibrium',
            source='https://arxiv.org/abs/astro-ph/0203057',
            adaptation='Borrow population-aware local refinement, using square-root population scaling in2D to preserve initial average spacing. No SPH dynamics, conserved mass or physical guarantee.'),
        gate='Select highest1MB15 warm arm only if B15>=.27 and B2000 paired lower>=-.03 versus independent child source10. Queue8M graph and only selected250-update fit if1200s graph plus7200s fit bound can finish before13:01:16UTC. Otherwise stop large. No update/density sweep.',
        protected_roles_opened=False))
    qualification=ROOT/'reports/round40-warm-qualification-v1.json'
    old_job('r40-qualification', 'qualify_joint_warm', [], qualification, [], threads=1, seconds=180, priority=14)
    candidates={}
    for i, arm in enumerate(['warm','density']):
        name=fit_names[panels[0]][arm]
        fit=ROOT/'fits'/name/'fit.json'
        old_job(f'r40-fit-{arm}-1m','joint_warm_layout',[panels[0],arm,4],fit,
            [qualification,ROOT/'data/local-graphs'/names[panels[0]]/'complete.json'],threads=4,seconds=2400)
        score=scorepath(name,'joint250')
        queue_job(f'r40-score-{arm}-1m','joint_warm_score',[panels[0],arm],score,[fit],
            priority=16,gpu=True,seconds=600,threads=4,memory=14,disk=.025)
        candidates[arm]=str(score)
    controls={k:str(scorepath(n,m)) for k,n,m in [('child-source10',child,'micro_source10'),
        ('child-mean1',child,'mean1'),('parent-source10',PARENT,'micro_source10')]}
    tag='round40-warm-1m'
    immutable(ROOT/'registrations'/f'{tag}-scale-comparison-v1.json',dict(status='registered',created_utc=now(),
        candidates=candidates,controls=controls,condition='Joint transductive fitting versus independent insertion'))
    queue_job(tag+'-comparison','joint_readout',[tag],ROOT/'reports'/f'{tag}-scale-comparison-v1.json',
        list(candidates.values())+list(controls.values()),priority=20,seconds=180,threads=2,memory=4,disk=.01)
    print('ROUND40 REGISTERED; no large fit queued',now())


if __name__ == '__main__':
    run()
