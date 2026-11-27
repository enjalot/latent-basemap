"""Actual 2M/4M support and dimension comparisons with matched source owners."""
from .common import *
from .stage_benchmarks import job
from .support_context import features
from .support_readout import diagnostics
import copy


def run():
    conditions = [(2000000, 512), (4000000, 512)]
    names = [f'support{m//1000000}m-N3-metis{k}extruded-s42-cold1000-s42' for m, k in conditions]
    teachers = [x for name in names for x in [name, name.replace('-cold1000-s42', '-cold1000-fermi-u65536-s42')]]
    rp = ROOT/'registrations/support-voxels-v1.json'
    immutable(rp, dict(status='registered', created_utc=now(), conditions=conditions, teachers=teachers,
        methods=['mean1', 'micro_source10', 'world_bce256_f32'],
        selection='Extension of previously eligible 2M 3D frozen-support methods to actual 4M support; 2M512 newly fitted for matched dimension comparisons.',
        screen='4096 public development queries and the same independently inserted heldout 1M references at each support size.',
        geometry='Reuse exact 512 source-graph owners and XY rectangles from the corresponding current 2D support atlas. Extrude by median sqrt(XY area), preserving volume proportional to training population. Exact source-anchor votes match the 2D route.',
        parent='Only independently reviewed corrected current N3 parents, with all role IDs and model hashes verified. 2M projection extension must reuse identical model weights.',
        fit='250 exaggerated plus 750 ordinary heavy-tail tSNE updates; dof .7, Barnes-Hut theta .5, seed42, eight single-thread workers. Per-owner isotropic export.',
        occupancy='Same 65536 updates and 4.194304 anchor passes as matched 2D: batch128 at2M,256 at4M, fixed15 occupancy, particle-radius trust region.',
        unusual_idea=dict(source='https://arxiv.org/abs/1512.08291',
            title='ePlace-3D: Electrostatics based Placement for 3D-ICs',
            adaptation='Carry a fixed 2D partition into a third placement dimension while preserving ownership and population-proportional volume. Compare density and retrieval before/after local occupancy correction.',
            limitation='Geometric transfer analogy; no implementation of the paper electrostatic solver or claim of inherited wirelength guarantees.'),
        comparisons='Dimension at identical per-scale owners; support2M versus4M at512 owners. Existing2M256 is an additional capacity reference, not a matched dimension control.',
        scaleup='After paired heldout1M comparison, extend nondominated retrieval/source-distance conditions to nested1M,2M,4M,8M projection references. Report density, tails, load and cost separately.',
        qualification=bind(ROOT/'reports/support-voxel-qualification-v1.json'),
        base_registration=bind(ROOT/'registrations/support-insertion-v1.json'),
        protected_roles_opened=False, source=bind(Path(__file__))))
    for (m, k), name in zip(conditions, names):
        partition = name.removesuffix('-cold1000-s42')
        pf = ROOT/'partitions'/partition/'partition.json'
        coarse = pf.parent/'coarse-parent.json'
        graph = ROOT/'data/local-graphs'/partition/'complete.json'
        old = ROOT/'partitions'/f'support{m//1000000}m-N2-metis{k}-s42'
        deps = [old/'partition.json', old/'coarse-parent.json',
                ROOT/'data/local-graphs'/old.name/'complete.json', ROOT/'reports/support-voxel-qualification-v1.json']
        if m == 4000000:
            deps += [ROOT/'benchmarks/openalex-denseon/4m/N3/review.json']
        manifest = ROOT/'data/support-voxels'/str(m)/'complete.json'
        job(partition+'-prepare', [PYTHON, '-m', MODULE+'.support_voxel_atlas', m],
            seconds=900, threads=2, memory=8, disk=.25, outputs=[manifest], dependencies=deps, priority=37)
        fp = ROOT/'fits'/name/'fit.json'
        job(name+'-fit', ['/data/latent-basemap/sandbox/hier-relayout-20261017/env/bin/python',
                         '-m', MODULE+'.support_voxel_layout', partition],
            fit=True, seconds=18000, threads=8, memory=20, disk=.2,
            outputs=[fp], dependencies=[manifest, graph, coarse], priority=52)
        occname = name.replace('-cold1000-s42', '-cold1000-fermi-u65536-s42')
        occ = copy.deepcopy(read(ROOT/'registrations/round01-reference-occupancy-1m-v1.json'))
        occ.update(name=occname, parent=str(fp), batch=128 if m == 2000000 else 256,
                   panel=f'training-support-{m}-N3', decision=bind(rp),
                   dimension_qualification=bind(ROOT/'reports/support-voxel-qualification-v1.json'), created_utc=now())
        op = ROOT/'registrations'/(occname+'.json')
        immutable(op, occ)
        job(occname+'-fit', [PYTHON, '-m', MODULE+'.support_occupancy', op],
            gpu=True, fit=True, seconds=1800, threads=4, memory=30 if m == 2000000 else 38, disk=.2,
            outputs=[ROOT/'fits'/occname/'fit.json'], dependencies=[fp], priority=29)
        for teacher in [name, occname]:
            f = ROOT/'fits'/teacher/'fit.json'
            prep = ROOT/'data/microcharts'/teacher/'complete.json'
            job(teacher+'-micro-prepare', [PYTHON, '-m', MODULE+'.support_voxel_microchart', 'prepare', teacher],
                seconds=1200, threads=4, memory=8, disk=.06, outputs=[prep], dependencies=[f, coarse], priority=35)
            for method in ['mean1', 'micro_source10', 'world_bce256_f32']:
                outputs = []
                for role, n in [('dev_queries', 4096), ('ref_heldout', 1000000)]:
                    output = ROOT/'placements'/teacher/method/f'{role}.00000000-{n}.json'
                    outputs.append(output)
                    deps = [f, coarse]
                    if method == 'micro_source10':
                        deps += [prep, features(m, role, 0, n)]
                    module = 'support_voxel_microchart' if method == 'micro_source10' else 'support_voxel_insert'
                    job(teacher+'-'+method+'-'+role, [PYTHON, '-m', MODULE+'.'+module, teacher, method, role, 0, n],
                        gpu=method.startswith('world'), seconds=1800 if n > 4096 else 180, threads=4,
                        memory=14, disk=.03, outputs=[output], dependencies=deps, priority=36)
                score = ROOT/'scale-scores'/teacher/method/'heldout-1000000/summary.json'
                job(teacher+'-'+method+'-score-heldout', [PYTHON, '-m', MODULE+'.support_score', teacher, method, 'heldout-1000000'],
                    gpu=True, seconds=300, threads=4, memory=12, disk=.05, outputs=[score], dependencies=outputs, priority=22)
                diagnostics(teacher, method, 'heldout-1000000', 'voxel-support-diagnostics-'+teacher+'-'+method)
    def score(teacher, method):
        return ROOT/'scale-scores'/teacher/method/'heldout-1000000/summary.json'
    def compare(tag, control, candidates):
        cr = ROOT/'registrations/support-voxel-comparisons'/(tag+'.json')
        output = ROOT/'reports/support-voxel-comparisons'/(tag+'.json')
        immutable(cr, dict(control=str(control), candidates={k: str(v) for k, v in candidates.items()},
                           output=str(output), parent_registration=bind(rp)))
        job('support-voxel-compare-'+tag, [PYTHON, '-m', MODULE+'.support_comparison_v2', cr],
            seconds=300, threads=2, memory=6, disk=.02, outputs=[output],
            dependencies=[control, *candidates.values()], priority=30)
    for teacher in teachers:
        teacher2d = teacher.replace('-N3-', '-N2-').replace('512extruded', '512')
        for method in ['mean1', 'micro_source10', 'world_bce256_f32']:
            compare('dimension-'+teacher+'-'+method, score(teacher2d, method), {'3d': score(teacher, method)})
            if 'fermi' not in teacher:
                occ = teacher.replace('-cold1000-s42', '-cold1000-fermi-u65536-s42')
                compare('occupancy-'+teacher+'-'+method, score(teacher, method), {'occupancy': score(occ, method)})
        compare('insertion-'+teacher, score(teacher, 'mean1'),
                {method: score(teacher, method) for method in ['micro_source10', 'world_bce256_f32']})
    for suffix in ['-cold1000-s42', '-cold1000-fermi-u65536-s42']:
        small = 'support2m-N3-metis512extruded-s42'+suffix
        large = 'support4m-N3-metis512extruded-s42'+suffix
        for method in ['mean1', 'micro_source10', 'world_bce256_f32']:
            compare('scale-'+suffix.strip('-')+'-'+method, score(small, method), {'4m': score(large, method)})
    print('SUPPORT VOXEL TRANSFER STAGED', teachers, flush=True)


if __name__ == '__main__':
    run()
