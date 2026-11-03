"""Register a matched sparse-exposure screen of masked momentum updates."""
from .common import *
from .launch_round18 import queue_job, scorepath


def run():
    base = read(ROOT/'registrations/round50-v1.json')
    arms = ['localclock', 'maskedglobal']
    reg = dict(status='registered', created_utc=now(),
        question='Does updating moments only for rows appearing in sampled interactions remove the sparse-exposure failure?',
        unusual_idea=dict(name='Sparse embedding-table optimization and row-local optimizer clocks',
            sources=['https://arxiv.org/abs/1106.5730', 'https://docs.pytorch.org/docs/2.11/generated/torch.optim.SparseAdam.html'],
            adaptation='Sparse interactions motivate updating only visited rows. Two synchronous variants isolate moment masking from per-row bias correction. No asynchronous Hogwild convergence theorem or SparseAdam equivalence is claimed.'),
        basis=[bind(ROOT/'reports/round50-exposure-1m-scale-comparison-v1.json'), bind(ROOT/'reports/round50-exposure-8m-scale-comparison-v1.json')],
        parents=base['parents'], arms=arms, movement='particle',
        batch={'heldout-1000000':64, 'projection-8000000':512},
        steps={'heldout-1000000':8192, 'projection-8000000':8192},
        optimizer_parameters={a:dict(lr=.02, betas=[.9,.999], eps=1e-8) for a in arms},
        fit_names={p:{a:f'joint{n}m-fixed512-fermi-row-{a}-u8192-s42' for a in arms}
            for p,n in [('heldout-1000000',1), ('projection-8000000',8)]},
        parameters='Same source15, sampling, refresh1024, particle cap, tau.1, penalty.01, seed42 and8192 updates as R50. Gradients gather unique interaction rows, aggregating duplicates. Inactive rows retain values, moments and clocks exactly. Global cosine decay remains tied to updates. Localclock bias correction uses row visits; maskedglobal uses global step.',
        qualification='CPU and CUDA comparisons with dense Adam when every row participates; independent row Adam with skipped global steps; inactive-state bitwise checks; dense versus gathered objective and gradients with duplicates.',
        gate='At 1M require positive paired B15 lower versus rawjoint250 and corrected-rate dense R50, and B2000 lower >= -.002 versus raw. Select highest B15 eligible arm, then one 8M pilot within deadline and resource caps.',
        condition='All evaluated queries and references participate jointly; exposed development comparisons, not unseen insertion.',
        protected_roles_opened=False)
    reg['sources'] = [bind(Path(__file__).with_name(f)) for f in
        ['row_adam_core.py', 'qualify_row_adam.py', 'joint_row_fermi.py', 'joint_row_score.py']]
    immutable(ROOT/'registrations/round54-v1.json', reg)
    qualification = ROOT/'reports/round54-row-adam-qualification-v1.json'
    queue_job('r54-qualify', 'qualify_row_adam', [], qualification, priority=15,
        gpu=True, seconds=180, threads=2, memory=4, disk=.001)
    panel = 'heldout-1000000'
    scores = []
    for arm in arms:
        name = reg['fit_names'][panel][arm]
        fit = ROOT/'fits'/name/'fit.json'
        queue_job('r54-fit-'+arm+'-1m', 'joint_row_fermi', [panel,arm,8192], fit,
            [qualification, ROOT/'fits'/reg['parents'][panel]/'fit.json'], priority=34,
            gpu=True, fit=True, seconds=600, threads=2, memory=12, disk=.04)
        out = scorepath(name,'jointfermi',panel)
        scores.append(out)
        queue_job('r54-score-'+arm+'-1m', 'joint_row_score', [panel,arm], out, [fit],
            priority=15, gpu=True, seconds=300, threads=4, memory=8, disk=.005)
    tag = 'round54-row-clock-1m'
    controls = {'rawjoint250':str(scorepath(reg['parents'][panel],'joint250',panel)),
        'dense_lowrate':str(scorepath(base['fit_names'][panel]['linear_lr'],'jointfermi',panel)),
        'dense_originalrate':str(scorepath(base['fit_names'][panel]['base'],'jointfermi',panel))}
    immutable(ROOT/'registrations'/f'{tag}-scale-comparison-v1.json', dict(status='registered',
        created_utc=now(), candidates={a:str(s) for a,s in zip(arms,scores)}, controls=controls))
    queue_job(tag+'-comparison', 'joint_readout_v2', [tag], ROOT/'reports'/f'{tag}-scale-comparison-v1.json',
        scores+list(controls.values()), priority=20, seconds=120, threads=2, memory=4, disk=.002)
    queue_job('r52-coordinate-diagnostic', 'query_crn_diagnostic', [],
        ROOT/'reports/round52-crn-coordinate-diagnostic-v1.json', priority=20,
        seconds=120, threads=2, memory=2, disk=.001)
    print('R54 registered; only 1M screen queued. R52 diagnostic queued.', flush=True)


if __name__ == '__main__':
    run()
