"""Write the final readable report after all numerical jobs are terminal."""
from datetime import datetime
from .common import *
from .scheduler import alive,disk_used

NAMES={'openalex-denseon':'OpenAlex','monet-dino-pca768':'DINO PCA'}

def effect(r,b):
    x=r['budgets'][b];lo,hi=x['ci95']
    return f"{100*x['difference']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"

def link(label,path):return f'[{label}]({path})'

def run():
    decision=read(ROOT/'reports/research-decision-v1.json');assert decision['status']=='complete'
    assert read(ROOT/'reports/numerical-final-v1.json')['status']=='passed'
    assert read(ROOT/'reports/source-change-review-final-v1.json')['status']=='passed'
    assert read(ROOT/'reports/figures-reviewed-v1.json')['status']=='passed'
    for p in (ROOT/'jobs').glob('*/state.json'):
        s=read(p);assert not (s['status']=='running' and (alive(s.get('controller',{})) or alive(s.get('child',{}))))
    receipts=[read(p) for p in (ROOT/'jobs').glob('*/receipt.json')]
    gpu=sum(r['gpu_stage_seconds'] for r in receipts)/3600;cpu=sum(r['cpu_seconds'] for r in receipts)/3600
    contract=read(ROOT/'campaign.json');elapsed=(datetime.fromisoformat(now())-datetime.fromisoformat(contract['created_utc'])).total_seconds()/3600
    outputs=disk_used(ROOT)/1024**3
    small=read(ROOT/'reports/coordinate-teacher-readout-v1.json')
    replication=read(ROOT/'reports/coordinate-teacher262-readout-v1.json')
    insertion=read(ROOT/'reports/coordinate-insertion-control-readout-v1.json')
    dimension=read(ROOT/'reports/openalex-parent-dimension-contrast-v1.json')
    text=[]
    def add(s=''):
        if text and text[-1].startswith('#') and s:text.append('')
        text.append(s)
    def table(headers,rows):
        add('| '+' | '.join(headers)+' |');add('| '+' | '.join('---' for _ in headers)+' |')
        for row in rows:add('| '+' | '.join(map(str,row))+' |')
        add()
    add('# Tile-contained basemap research')
    add(f'**Machine:** GSV. **Completed:** {now()}. **Campaign window:** {contract["created_utc"]} to {contract["deadline_utc"]}.')
    add()
    add('Fixed tile ownership remains promising. Coordinate optimization with source-anchor insertion improves small-scale retrieval inside immutable owners. The tested small shared neural residual does not meet the useful-gain criteria on the required 2M-support maps at 8M unseen or 10M mixed references. This campaign has not established a fast neural zoom model or a large-scale coordinate/insertion result.')
    add()
    add('The full reviewed campaign and its bounded diagnostic follow-ups are complete. Next, '+decision['next_research_direction'][0].lower()+decision['next_research_direction'][1:])
    add()
    add('## The required scale check')
    add('All four required 2D adaptations used the complete 2M training support and graph, 32,768 updates, a frozen accepted parent and matched tile-only/ghost work. Each was evaluated with all 4,096 exposed development queries against the fixed 1M panel, separate 1M/2M/4M/8M projection prefixes, and 10M mixed references. The optional OpenAlex 3D pair also completed fixed-1M, 8M and 10M checks.')
    add()
    add('B15/B250/B2000 measure recovery of 15 nearest source-space neighbors among 15/250/2,000 map candidates. The table reports ghost minus matched tile-only control at **8M unseen references**, in percentage points with paired 95% query-family intervals. Middle levels target B250; fine levels target B15. No tested large level passes the registered benefit gate.')
    add()
    rows=[]
    for ds,d in [('openalex-denseon',2),('monet-dino-pca768',2),('openalex-denseon',3)]:
        r=read(ROOT/'comparisons'/f'{ds}-2000000-N{d}-s42/projection-8000000.json')
        for v in r['levels']:
            c=v['candidate_vs_control'];z=v['level'];b='B250' if z==2 else 'B15'
            rows.append([f'{NAMES[ds]} {d}D','Middle' if z==2 else 'Fine',b,effect(c,b),effect(c,'B2000')])
    table(['Condition','Level','Primary budget','Primary change, pp [95% CI]','B2000 change, pp [95% CI]'],rows)
    add('The 10M mixed check agrees with the negative neural result. It contains 2M fitted plus 8M unseen references and is not an unseen-only population. At 262K, neither neural pair reaches its useful-gain threshold; fine B15 effect signs change across the two adapter seeds. Those repeats share the same trained parent and grid. The one feature-reuse repair also failed its 65K screen. FineWeb expansion was deferred by the stop rule.')
    add()
    add(link('Large density curves',ROOT/'delivery/figures/large-density.png')+' · '+link('Paired large effects',ROOT/'delivery/figures/large-paired-effects.png')+' · '+link('Voxel effects',ROOT/'delivery/figures/voxel-effects.png')+' · '+link('262K neural repeats',ROOT/'delivery/figures/intermediate-seeds.png'))
    add()
    add('## Useful geometry inside fixed owners')
    add('The coordinate diagnostic learns one residual per training point and level, then places unseen points against frozen training coordinates using 15 source-space anchors and 256 optimization steps. It optimizes through the containment rule; it does not fit an unconstrained map and clip it afterward. Its extra source search and insertion work are part of the method.')
    add()
    add('At 65K, both fixed-owner methods pass the fine-level small screen. These are fine-level differences from the matched parent on the frozen 1,024-family development screen:')
    add()
    rows=[]
    for r in small['parent_comparisons']:
        if r['candidate_level']==3 and 'teacher_unconstrained' not in r['candidate_key']:
            rows.append([NAMES[r['dataset']],'Ghost' if 'teacher_ghost' in r['candidate_key'] else 'Tile only',effect(r,'B15'),effect(r,'B250'),effect(r,'B2000')])
    table(['Condition','Coordinate method','B15 change, pp [95% CI]','B250 change, pp [95% CI]','B2000 change, pp [95% CI]'],rows)
    add('One bounded 262K replication was admitted after those positive results. It uses the same recipe, the already-prepared actual 262K supports and parents, 8,192 updates, and all 4,096 development queries against 262K unseen references. It has 1,048,576 independent coordinate scalars, versus roughly 264K parameters in the neural residual. It is a geometric diagnostic, not a capacity-matched neural comparison.')
    add()
    rows=[]
    for r in replication['parent_comparisons']:
        z=r['candidate_level'];b='B250' if z==2 else 'B15'
        lead=next(v for v in replication['leads'] if v['model']==r['candidate_key'] and v['level']==z)
        rows.append([NAMES[r['dataset']],'Ghost' if 'teacher_ghost' in r['candidate_key'] else 'Tile only','Middle' if z==2 else 'Fine',b,effect(r,b),'Pass' if lead['passes'] else 'Fail'])
    table(['Condition','Coordinate method','Level','Primary budget','Change from parent, pp [95% CI]','Benefit + retention'],rows)
    add('The retention checks include B2000, supported-cohort B250, and the fraction of queries with zero B250 recovery. The complete tables retain every endpoint and guard failure, including fitted-query scores. Neither the 65K nor 262K result is a 2M/8M validation.')
    add()
    add('Fine tile-only coordinates pass in both conditions: OpenAlex gains 3.94 pp B15 [3.62, 4.26], and DINO gains 4.86 pp [4.32, 5.39]. OpenAlex\'s other coordinate levels fail because supported-cohort intervals cross the −3 pp retention margin; those intervals also include zero, so the failures do not establish large cohort harm. DINO passes both levels for both coordinate methods.')
    add()
    add(link('Small mechanisms and coordinate methods',ROOT/'delivery/figures/small-mechanisms-and-teachers.png')+' · '+link('262K coordinate replication',ROOT/'delivery/figures/coordinate-replication.png'))
    add()
    add('## Separate coordinate learning from insertion')
    add('Four post-screen 65K controls keep the parent training coordinates unchanged while using exactly the same source anchors, owners and iterative insertion. The following fine-level contrasts isolate the additional effect of learning the training coordinates; both sides already receive the more expensive insertion procedure.')
    add()
    rows=[]
    for r in insertion['coordinate_learning_comparisons']:
        if r['candidate_level']==3:rows.append([NAMES[r['dataset']],'Ghost' if 'teacher_ghost' in r['candidate_key'] else 'Tile only',effect(r,'B15'),effect(r,'B250'),effect(r,'B2000')])
    table(['Condition','Method','Learning effect B15, pp [95% CI]','Learning effect B250, pp [95% CI]','Learning effect B2000, pp [95% CI]'],rows)
    add('At 65K, unchanged-parent insertion recovers nearly all of the OpenAlex gain: learning the training coordinates adds only 0.04–0.08 pp fine B15, with intervals including zero. On DINO it adds 1.39 pp [0.64, 2.07] for tile-only coordinates and 2.16 pp [1.36, 2.97] with ghost context. The next large-scale comparison should retain unchanged-parent insertion as a cheap baseline alongside the fine tile-only coordinate method.')
    add()
    add('The coordinate-versus-neural contrast therefore cannot be attributed solely to neural capacity or optimization. The inference procedures have different access to training neighbors and different costs. These controls were added after the coordinate screen and are exploratory development evidence; they were not repeated at 262K.')
    add()
    add(link('Insertion ablation',ROOT/'delivery/figures/insertion-control.png'))
    add()
    add('## Extra dimension, boundaries and crowding')
    add('The accepted OpenAlex 3D parent retains an advantage over its 2D parent at large reference counts. This is separate from the new voxel residual, which fails its improvement gate. One condition and one paired seed do not establish transfer to the other benchmark conditions.')
    add()
    rows=[]
    for r in dimension['comparisons']:
        if r['training_rows']==2000000:rows.append([r['panel'],effect(r,'B15'),effect(r,'B250'),effect(r,'B2000')])
    table(['Reference population','3D − 2D B15, pp [95% CI]','B250, pp [95% CI]','B2000, pp [95% CI]'],rows)
    add('At 8M, fine-view coverage under immutable ownership is:')
    add()
    rows=[]
    for ds in NAMES:
        p=ROOT/'views'/f'{ds}-2000000-N2-ghost-s42/z3/projection-8000000/summary.json';v=read(p)['panels'];a,b=v['own_tile'],v['neighbor_tiles']
        rows.append([NAMES[ds],f"{100*a['mean_coverage']:.2f}%",f"{100*a['coverage_quantiles'][1]:.2f}%",f"{100*b['mean_coverage']:.2f}%",f"{100*b['coverage_quantiles'][1]:.2f}%",f"{a['mean_eligible_count']:,.0f}"])
    table(['Condition','Own tile mean','Own tile p05','3×3 neighbors mean','Neighbors p05','Mean own-tile references'],rows)
    add('Neighbor loading helps the coverage tail, but B250 barely changes: most missing source neighbors are already eligible and are missed by ranking. The accounting retains the unrestricted truth denominator: **1 − recall = excluded truth + eligible truth missed**. Training ghost context does not make an unloaded reference visible.')
    add()
    add('A final matched viewport check confirms that the positive 262K fine tile-only method retains its gain when only the owner tile is loaded. These are descriptive paired mean differences from the same parent over all 4,096 queries, with the unrestricted source-neighbor denominator; no new advancement gate or confidence interval was added for this check.')
    add()
    rows=[]
    for ds in NAMES:
        base=read(ROOT/'views'/f'{ds}-262144-N2-s42-parent/z3/heldout-262144/summary.json')['panels']
        candidate=read(ROOT/'views'/f'{ds}-262144-N2-teacher_tile_only-s42/z3/heldout-262144/summary.json')['panels']
        for policy,label in [('own_tile','Own tile'),('neighbor_tiles','3×3 neighbors')]:
            a,b=base[policy],candidate[policy]
            rows.append([NAMES[ds],label,f"{100*a['mean_coverage']:.2f}%",*[f'{100*(y-x):+.2f}' for x,y in zip(a['mean_recall'][:3],b['mean_recall'][:3])]])
    table(['262K condition','Loaded references','Source-neighbor coverage','B15 change, pp','B250 change, pp','B2000 change, pp'],rows)
    add('Coverage is identical for the parent and coordinate method because ownership is frozen. Own-tile fine B15 gains remain +3.98 pp on OpenAlex and +4.91 pp on DINO. This validates compatibility with the proposed tiled display at 262K; it does not establish performance at 2M support or 8M references.')
    add()
    add('The initial grid is coarse and uneven: OpenAlex occupies only 5/15 training cells at middle/fine levels, and DINO 10/30. The largest OpenAlex fine cell contains 537,818 training rows. This does not rule out deeper or adaptive ownership layouts. The ghost contrast also changes positive support and the negative mixture together. Although only 25% of negative pairs are global, their share of expected negative weight is 53.70% for OpenAlex and 72.87% for DINO at the fine level. A future boundary experiment should hold that balance fixed.')
    add()
    add(link('Parent dimension contrast',ROOT/'delivery/figures/parent-dimension.png')+' · '+link('Coverage versus ranking',ROOT/'delivery/figures/coverage-and-ranking.png')+' · '+link('Boundary and occupancy',ROOT/'delivery/figures/boundary-and-occupancy.png'))
    add()
    add('## Tiling contract and practical cost')
    add('The earlier '+link('simulation and adaptive-grid review',LABS/'research/reviews/2026-10-19-adaptive-grids-and-zoom-conditioned-basemaps.md')+' separates ownership, interaction support and display eligibility. This study adds immutable ownership for the tiled UX; cross-owner interactions remain possible without moving or duplicating the exported record.')
    add()
    add('The overview stays unchanged. All scored contained outputs preserve their frozen owner; parent/child addressing and exported ID sets are checked. Nine 2M-model deployment indexes combine the exact 2M training and 8M projection populations, with no lost or duplicated IDs when replacing parents by children. Local coordinates reconstruct the saved world coordinates bitwise. Loading another viewport does not recompute or reroute a point. Smooth transitions were not an advancement criterion.')
    add()
    add('These deployment indexes belong to the tested 2M parents and neural residuals. The positive small coordinate methods remain research artifacts. Their iterative placement can be offline work for a tiled experience; it need not run when panning. Fast insertion of new points is a separate requirement.')
    add()
    large_keys=[f'{ds}-2000000-N2-{arm}-s42' for ds in NAMES for arm in ('ghost','tile_only')]
    wanted={str(ROOT/'fits'/k/'fit_receipt.json') for k in large_keys}
    jobs=[r for r in receipts if r['status']=='complete' and wanted.intersection(r['expected_outputs'])]
    additional=sum(r['gpu_stage_seconds'] for r in jobs)/60
    fitting=sum(read(ROOT/'fits'/k/'fit_receipt.json')['fit_seconds'] for k in large_keys)/60
    add(f'The four required 2M adaptation jobs used **{additional:.2f} GPU-job minutes**, including projection and checks; fitting itself used {fitting:.2f} minutes. Their 4,096-row neural inference was 1.43–1.57× parent latency. Coordinate methods instead require source-anchor search and iterative insertion; their fit, search and insertion costs are retained separately. Reused parent fitting is a sunk cost, not included in new campaign work.')
    add()
    add(f'All scheduled work, including failures and audits, used **{gpu:.3f} GPU-job hours**, **{cpu:.3f} CPU-core hours**, and approximately **{outputs:.2f} GiB** of outputs. The campaign completed in {elapsed:.2f} wall hours, within its 24-hour window and the 8 GPU-job-hour / 120 CPU-core-hour / 15-GiB ceilings. Lightweight orchestration and this report rendering are not metered; final exact totals are in the closeout manifest.')
    add()
    add('## Validation and limits')
    add('Source truth is independent for each reference population. Saved ranks, exact tie credit, budget arithmetic, cohort labels and paired bootstrap intervals were independently replayed. Model reloads, full-row containment, viewport scalar witnesses, local-coordinate reconstruction and deployment identity checks passed. Full-query CPU scoring remained the scientific backend throughout; the experimental GPU ranker was qualified only on synthetic cases and a 64-query 8M canary, and was not adopted.')
    add()
    add('Rejected attempts remain in the ledger: two pre-fit containment qualifications, a source-truth metadata-wrapper failure recovered by independent review, two optional feature pilots that exhausted GPU memory before fitting, and six initial coordinate runs rejected by the real single/batch insertion witness. The corrected fixed-size arithmetic batch passed full-step real-data permutation and single-point checks before reruns. No failed attempt was silently replaced.')
    add()
    add('All results use exposed development queries; protected/test roles stayed closed. Query-family intervals do not substitute for parent-seed replication. The 2M interventions have one paired seed per condition; 262K neural repeats vary the adapter seed only. The coordinate follow-ups and insertion controls were chosen after small-scale outcomes. The experiment tests one coarse ownership layout and one combined interaction recipe, not every form of hierarchy or tiling.')
    add()
    add('## Retained evidence')
    for label,path in [('Research decision',ROOT/'reports/research-decision-v1.json'),('Numerical audit',ROOT/'reports/numerical-final-v1.json'),('Source-change review',ROOT/'reports/source-change-review-final-v1.json'),('Absolute scores',ROOT/'delivery/tables/absolute-scores.csv'),('Paired effects and intervals',ROOT/'delivery/tables/paired-effects.csv'),('Cohorts',ROOT/'delivery/tables/cohorts.csv'),('Model and incremental costs',ROOT/'delivery/tables/models-and-costs.csv'),('Viewport scores',ROOT/'delivery/tables/viewport-coverage.csv'),('Final job costs',ROOT/'delivery/tables/final-job-costs.csv'),('Final manifest',ROOT/'delivery/final-manifest.json'),('Process notebook',LABS/'logs/process/2026-10-22_tile-zoom-campaign.md'),('Implementation and export format',REPO/'experiments/tile_zoom_20261022/README.md')]:add('- '+link(label,path))
    add()
    out=ROOT/'delivery/README.md';assert not out.exists();out.write_text('\n'.join(text)+'\n')
    print('Final readable report written',out)

if __name__=='__main__':run()
