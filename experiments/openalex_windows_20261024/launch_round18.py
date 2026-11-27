"""Freeze and queue actual2M transfer; the full loss dose remains result-gated."""
from .common import *
from .jobs import spec
from .queue import enqueue


PARENT = 'scale2m-N2-metis256-s42-tsne15_heavy-s42'
SWAP = PARENT+'-swap_semantic-p512-s42'
PILOT = PARENT+'-trustfermi-t01-r1-u8192-s42'
FULL = PARENT+'-trustfermi-t01-r1-u65536-s42'


def scorepath(name, method, panel='heldout-1000000'):
    return ROOT/'scale-scores'/name/method/panel/'summary.json'


def queue_job(jid, module, args, output, deps=(), priority=25, **limits):
    p = spec(jid, MODULE+'.'+module, args, outputs=[output], **limits)
    enqueue(p, dependencies=deps, priority=priority)


def evaluate(name, prefix):
    fit = ROOT/'fits'/name/'fit.json'
    for method in ('mean1', 'world_bce256'):
        receipts = []
        for role, count in [('dev_queries', 4096), ('ref_heldout', 1000000)]:
            out = ROOT/'placements'/name/method/f'{role}.00000000-{count}.json'
            queue_job(prefix+'-place-'+method+'-'+role, 'scale_place_v2',
                [name, method, role, 0, count], out, [fit], priority=33,
                gpu=method=='world_bce256', seconds=1800, threads=2, memory=14, disk=.012)
            receipts.append(out)
        queue_job(prefix+'-score-'+method, 'scale_score_gpu', [name, method, 'heldout-1000000'],
            scorepath(name, method), receipts, priority=16, gpu=True, seconds=600, threads=4, memory=14, disk=.025)
    probe = ROOT/'reports/training-probe'/name/'summary.json'
    queue_job(prefix+'-probe', 'training_probe_extension', [name], probe,
        [fit, ROOT/'data/training-probe/complete.json'], priority=18,
        gpu=True, seconds=900, threads=4, memory=16, disk=.045)
    tag = prefix
    immutable(ROOT/'registrations'/f'{tag}-scale-comparison-v1.json', dict(status='registered',
        created_utc=now(), candidates={m: str(scorepath(name, m)) for m in ('mean1', 'world_bce256')},
        controls={m: str(scorepath(PARENT, m)) for m in ('mean1', 'world_bce256')}))
    queue_job(prefix+'-comparison', 'scale_readout', [tag], ROOT/'reports'/f'{tag}-scale-comparison-v1.json',
        [scorepath(n, m) for n in (name, PARENT) for m in ('mean1', 'world_bce256')],
        priority=20, seconds=180, threads=2, memory=4, disk=.01)
    immutable(ROOT/'registrations'/f'{tag}-probe-comparison-v1.json', dict(status='registered',
        created_utc=now(), control=PARENT, candidates=[name]))
    queue_job(prefix+'-probe-comparison', 'probe_readout', [tag], ROOT/'reports'/f'{tag}-probe-comparison-v1.json',
        [probe, ROOT/'reports/training-probe'/PARENT/'summary.json'],
        priority=20, seconds=180, threads=2, memory=4, disk=.01)


def run():
    rp = ROOT/'registrations/round18-v1.json'
    immutable(rp, dict(status='registered', created_utc=now(), parent=PARENT,
        question='Do the small-panel graph matching and fixed15 occupancy gains survive actual2M training and independently inserted external references?',
        basis=[bind(scorepath(PARENT, 'mean1')), bind(ROOT/'reports/round13-trust-comparisons-v1.json'),
               bind(ROOT/'reports/training-graph-agreement-v1.json')],
        unusual_idea=dict(name='Particle occupancy relaxation and fixed-slot graph matching at actual2M scale',
            sources=['https://docs.onetep.org/onetep_edft_documentation.html',
                     'https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0121002'],
            adaptation='Transfer of qualified analogies; neither a physical simulation nor a reproduction of FAQ.'),
        fermi_steps=[8192, 65536], fermi_parameters='tau.1, radius1 initial-owner median map15 distance, Adam.02 cosine, 512 anchors/update, penalty.01, eight candidate refreshes. Separate fits from the same original teacher.',
        full_dose_gate=dict(pilot_fitted_B15_mean_gain_at_least=.002, pilot_fitted_B15_paired_lower_above=0,
            unseen_mean1_B15_paired_lower_at_least=-.0025, unseen_mean1_B2000_paired_lower_at_least=-.01,
            rule='All four gates required before launching65536. Use unchanged4096 fitted diagnostic and4096 unseen development panel. No protected-role opening.'),
        swap='512 semantic proposals per point, seed42; fixed coordinate multiset and original owners.',
        support='Inherited approximate train2M source15 graph. Exact4096-anchor probe agrees99.7624%; exact dev/probe truth never enters optimization.',
        evaluation='Fitted-node diagnostic is separate from unseen1M-reference insertion. Score mean1 and worldBCE; paired family intervals on unchanged unseen panel. Extend to8M/10M only after this readout.',
        protected_roles_opened=False))
    immutable(ROOT/'registrations/training-support-probe-extension-v1.json', dict(status='registered',
        created_utc=now(), preparation=bind(ROOT/'data/training-probe/complete.json'),
        teachers=[SWAP, PILOT, FULL], methods=['fitted', 'mean1', 'mean15'],
        interpretation='Same fitted-node diagnostic, never new unseen confirmation. No preparation/truth recomputation.'))
    topology = ROOT/'data/slot-swaps'/PARENT/'complete.json'
    queue_job('r18-swap-prepare', 'scale_swap', ['prepare'], topology,
        [ROOT/'fits'/PARENT/'fit.json'], seconds=1200, threads=4, memory=16, disk=2)
    queue_job('r18-swap-fit', 'scale_swap', ['semantic', 512, 42], ROOT/'fits'/SWAP/'fit.json',
        [topology], priority=28, fit=True, seconds=3600, threads=4, memory=16, disk=.08)
    queue_job('r18-fermi-pilot-fit', 'scale_fermi', [PARENT, 8192, 42], ROOT/'fits'/PILOT/'fit.json',
        [ROOT/'fits'/PARENT/'fit.json'], priority=32, gpu=True, fit=True,
        seconds=2400, threads=4, memory=24, disk=.06)
    evaluate(SWAP, 'r18-swap')
    evaluate(PILOT, 'r18-pilot')
    print('ROUND18 REGISTERED; full dose not queued', now())


if __name__ == '__main__':
    run()
