from .common import *
from .jobs import spec
from .queue import enqueue


def run():
    name = 'joint1m-N2-fixed512-tsne15_heavy-s42'
    rp = ROOT/'registrations/round01-reference-only-1m-v1.json'
    reg = dict(status='registered', created_utc=now(), round=1,
        question='Do cold local restarts and corrected occupancy exposure improve independently inserted queries when every query is excluded from map fitting?',
        partition=bind(WINDOW/'partitions'/name/'partition.json'),
        graph=bind(WINDOW/'data/local-graphs'/name/'complete.json'), reference_count=1000000,
        arms=['warm250', 'cold1000'], seed=42, workers=8,
        names={arm:f'reference1m-N2-fixed512-{arm}-s42' for arm in ['warm250','cold1000']},
        parameters='Warm density-scaled 250 normal updates; cold 250 exaggeration12 plus750 normal updates. Uniform15 reference-only affinities; Barnes-Hut theta.5,dof.7. Same512 frozen rectangles, reference-only centering/scaling/packing. Keep first16 reference rows from existing exact within-owner source90 graph.',
        condition='All1M references fitted, all4096 development queries excluded. Distinct from joint fitting and frozen2M insertion. Uses public heldout reference1M; do not identify it with projection prefix1M.',
        followup_occupancy=dict(updates=65536,batch=64,learning_rate=.0025,schedule='cosine',tau=.1,target=15,penalty=.01,refresh=8192,requires_reference_only_adapter_qualification=True),
        query_methods=['micro_source10','queryfermi_source10','querygeometry_source15_r1'],
        query_protocol='Freeze source regression, qualified64step query occupancy and577proposal geometry before scores. Same methods on every reference map; no fitted query or query-query interactions.',
        selection_gate='Candidate versus warm+geometry: pairedB15 lower>0 and pairedB2000 lower>=-.005; report allsix budgets,FFR,zero/tails/cohorts,owner violations and replay. Density diagnostics remain separate. Gate is exploratory on dev; any confirmation needs independently reserved identities and frozen recipe.',
        scale_plan='Advance eligible arms to projection4M and8M with matched reference-only condition and optimizer exposure. Keep historical joint8M28.79 and reference-only8M26.45 as separately labeled comparisons.',
        unusual_idea=dict(name='Out-of-sample manifold extension plus finite order-k rank-cell proposals',
            adaptation='Combine reference-only manifold fitting with fixed per-query occupancy and anchor-centroid candidates. This is not an exact order-k Voronoi construction or a reproduction of Nyström extension.',
            sources=['https://proceedings.neurips.cc/paper/2003/file/cf05968255451bdefe3c5bc64d550517-Paper.pdf','https://doi.org/10.1109/TC.1982.1676031']),
        protected_roles_opened=False, basis=bind(WINDOW/'delivery/next-round-proposal.md'))
    immutable(rp, reg)
    envpython='/data/latent-basemap/sandbox/hier-relayout-20261017/env/bin/python'
    def job(identifier,module,args,seconds,threads,memory,disk,fit,output,dependencies=()):
        p=ROOT/'specs'/f'{identifier}.job.json'
        immutable(p,dict(id=identifier,argv=[envpython,'-m',MODULE+'.'+module,*map(str,args)],
            gpu=False,is_fit=fit,seconds=seconds,threads=threads,memory_gib=memory,disk_gib=disk,expected_outputs=[str(output)]))
        enqueue(p,dependencies=dependencies,priority=20)
    qp=ROOT/'reports/reference-core-qualification-v1.json'
    job('r01-reference-core-qualify','qualify_reference',[],90,2,4,.01,False,qp)
    for arm,seconds in [('warm250',600),('cold1000',1500)]:
        job('r01-reference1m-'+arm,'reference_layout',[rp,arm],seconds,8,12,.08,True,
            ROOT/'fits'/reg['names'][arm]/'fit.json',[qp])


if __name__ == '__main__':
    run()
