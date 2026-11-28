"""Readable report and machine-readable result tables for the completed round."""
from .common import *
import csv
import json

NAMES={'openalex-denseon':'OpenAlex','monet-dino-pca768':'DINO'}


def csv_file(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    return bind(path)


def effect(c,b):
    v=c['budgets'][b];return f"{100*v['difference']:+.2f} [{100*v['ci95'][0]:+.2f}, {100*v['ci95'][1]:+.2f}]"


def run():
    out=ROOT/'delivery';out.mkdir(exist_ok=True);tables=[];absolute=[];paired=[];cohorts=[];factorial=[];models=[];viewrows=[]
    reports=[]
    for p in sorted((ROOT/'reports').glob('*.json')):
        if any(p.name.startswith(x) for x in ('insertion-dose-readout','insertion-numerics-impact','anchor-centred-readout','anchor-step-size-readout','large-','hierarchy-','boundary-','conditional-')):reports.append(p)
    def visit(v):
        if isinstance(v,dict):
            if 'candidate_key' in v and 'budgets' in v:
                for b,r in v['budgets'].items():paired.append(dict(dataset=v['dataset'],training_rows=v['training_rows'],panel=v['panel'],candidate=v['candidate_key'],control=v['control_key'],candidate_level=v['candidate_level'],control_level=v['control_level'],budget=b,candidate_recall=r['candidate'],control_recall=r['control'],difference=r['difference'],ci_lower=r['ci95'][0],ci_upper=r['ci95'][1]))
                for c in v['cohorts']:cohorts.append(dict(dataset=v['dataset'],panel=v['panel'],candidate=v['candidate_key'],control=v['control_key'],field=c['field'],cohort=c['label'],queries=c['queries'],families=c['families'],supported=c['supported'],B250_difference=c['b250_difference'],ci_lower=c.get('ci95',[None,None])[0],ci_upper=c.get('ci95',[None,None])[1]))
            elif 'coefficients' in v and 'scores' in v:
                dataset=read(next(iter(v['scores'].values()))['path'])['identity']['dataset']
                for b,r in v['budgets'].items():factorial.append(dict(dataset=dataset,contrast=v['contrast'],budget=b,difference=r['difference'],ci_lower=r['ci95'][0],ci_upper=r['ci95'][1],coefficients=json.dumps(v['coefficients'],sort_keys=True)))
            else:
                for child in v.values():visit(child)
        elif isinstance(v,list):
            for x in v:visit(x)
    for p in reports:visit(read(p))
    for p in sorted((ROOT/'scores').glob('*/z*/*/summary.json')):
        s=read(p)
        if 'identity' in s:i=s['identity']
        else:
            assert s['query_role']=='fitted_train_prefix4096'
            binding=read(s['fit']['path'])['binding']
            candidates=[ds for ds in NAMES if p.parts[-4].startswith(ds+'-')]
            assert len(candidates)==1 and binding.get('dataset',candidates[0])==candidates[0]
            i=dict(dataset=candidates[0],model=p.parts[-4],training_rows=binding['train_rows'],
                level=int(p.parts[-3][1:]),reference_panel=s['reference_panel'],query_role=s['query_role'])
        for b,r in s['score']['budgets'].items():absolute.append(dict(dataset=i['dataset'],model=i['model'],training_rows=i['training_rows'],level=i['level'],panel=i['reference_panel'],query_role=i['query_role'],queries=s['query_count'],budget=b,mean_recall=r['mean_recall'],p05_recall=r['p05_recall'],p50_recall=r['p50_recall'],p95_recall=r['p95_recall'],source=str(p)))
    for folder in sorted((ROOT/'fits').iterdir()):
        p=folder/'fit_receipt.json'
        if folder.is_symlink() or not p.exists():continue
        f=read(p);b=f['binding'];insertion=f.get('insertion',{})
        models.append(dict(model=folder.name,dataset=b['dataset'],training_rows=b['train_rows'],dimension=b['dimension'],seed=b['seed'],updates=f['actual_updates'],fit_seconds=f['fit_seconds'],insertion_steps=f['insertion_steps'],insertion_learning_rate=f.get('insertion_learning_rate',.05 if f['insertion_steps'] else None),insertion_seconds=sum(x.get('insertion_seconds',x.get('seconds',0)) for x in insertion.values()),trainable_parameters=f['trainable_parameters'],identity_fallback_rows=sum(x['identity_fallback_rows'] for x in insertion.values()),geometry_reused=f.get('geometry_training_reused',False),anchor_mean_precompute_seconds=f.get('anchor_mean_precompute_seconds',0),source=str(p)))
    for p in sorted((ROOT/'views').glob('*/z*/*/summary.json')):
        v=read(p)
        for label,r in v['panels'].items():viewrows.append(dict(model=p.parts[-4],level=v['level'],panel=p.parts[-2],policy=label,mean_coverage=r['mean_coverage'],p05_coverage=r['coverage_quantiles'][1],mean_eligible_count=r['mean_eligible_count'],B15=r['mean_recall'][0],B250=r['mean_recall'][1],B2000=r['mean_recall'][2],excluded=r['mean_excluded_truth'],source=str(p)))
    for name,rows in [('absolute-scores',absolute),('paired-effects',paired),('cohorts',cohorts),('factorial-contrasts',factorial),('models-and-costs',models),('viewport-coverage',viewrows)]:tables.append(csv_file(out/'tables'/f'{name}.csv',rows))
    stages={}
    for p in sorted((ROOT/'jobs').glob('*/receipt.json')):
        r=read(p);spec=read(p.with_name('state.json'))['spec'];module=spec['argv'][2].rsplit('.',1)[-1]
        stage=stages.setdefault(module,dict(stage=module,completed_jobs=0,failed_jobs=0,GPU_job_minutes=0.,CPU_core_minutes=0.,job_wall_minutes=0.))
        stage['completed_jobs']+=r['status']=='complete';stage['failed_jobs']+=r['status']=='failed'
        stage['GPU_job_minutes']+=r['gpu_stage_seconds']/60;stage['CPU_core_minutes']+=r['cpu_seconds']/60;stage['job_wall_minutes']+=r['wall_seconds']/60
    tables.append(csv_file(out/'tables/stage-cost-snapshot.csv',list(stages.values())))
    decisions={ds:read(ROOT/'reports'/f'large-{ds}-v1.json') for ds in NAMES};hierarchies={ds:read(ROOT/'reports'/f'hierarchy-{ds}-v1.json') for ds in NAMES}
    conditional=read(ROOT/'registrations/conditional-followups-v1.json');followups=[read(ROOT/'reports'/f"conditional-{c['id']}-v1.json") for c in conditional['cases']]
    extra=read(ROOT/'registrations/combined-dino-replication-admission-v1.json')
    followups.extend(read(ROOT/'reports'/f"conditional-{c['id']}-v1.json") for c in extra['cases'])
    numeric=read(ROOT/'reports/numerical-final-v1.json');assert numeric['status']=='passed'
    research_decision=read(ROOT/'reports/research-decision-v1.json');assert research_decision['status']=='complete'
    text=[];add=text.append
    def table(headers,rows):
        add('| '+' | '.join(headers)+' |');add('| '+' | '.join(['---']*len(headers))+' |')
        for row in rows:add('| '+' | '.join(map(str,row))+' |')
        add('')
    add('# Tile insertion, hierarchy and boundary experiments')
    add('')
    for paragraph in research_decision['summary_paragraphs']:add(paragraph);add('')
    add('Second round, October 22–23, 2026. These experiments use the accepted parents, actual 2M training support, all 4,096 exposed development queries and exact population-specific truth. Protected/test roles stayed closed. Placement is offline; tile loading reads one cached position per stable ID.')
    add('')
    add('B15, B250 and B2000 measure how much of each query’s 15 nearest source-vector neighbors appears among its nearest 15, 250 or 2,000 map points. Higher is better. Differences below are percentage points (pp), with paired 95% intervals that resample query-identity families. The 8M panel contains unseen references; the 10M panel adds the 2M training points to those same 8M references.')
    add('')
    add('The absolute-score table also retains earlier fitted-training-prefix diagnostics. Its query-role column separates those historical diagnostics from the exposed-development comparisons used for this round’s decisions.')
    add('')
    add('## What transferred to 2M')
    rows=[]
    for ds,r in decisions.items():
        for label in ('insertion','learning','total'):
            c=next(c for c in r['comparisons'] if c['panel']=='projection-8000000' and c['contrast']==label)
            rows.append([NAMES[ds],{'insertion':'Insertion − parent','learning':'Learned coordinates − insertion','total':'Learned coordinates − parent'}[label],effect(c,'B15'),effect(c,'B250'),effect(c,'B2000'),'pass' if r['decisions'][label]['passed'] else 'fail'])
    table(['Condition','8M unseen contrast','B15 pp [95% CI]','B250 pp [95% CI]','B2000 pp [95% CI]','Benefit + retention gate'],rows)
    add('The gate requires at least +0.5 pp B15 with a positive family-bootstrap lower bound at 8M, plus B2000/cohort/zero-recall retention at both 8M and 10M. The fixed 1M panel is a separate regression report. Learning is compared with the same source-anchor insertion on unchanged parent training coordinates; its gain is not inferred from a parent-only comparison.')
    add('')
    add('![Scale effects](figures/large-paired-effects.png)')
    add('')
    add('## Cheaper insertion and actual cost')
    add('None of the 0/16/64-step alternatives met the frozen common tolerances across both datasets and both coordinate geometries. The main work therefore keeps 256 steps. The anchor mean is a distinct baseline: its DINO parent B15 gain over 256-step insertion comes with a substantial B250 loss.')
    add('')
    add('CUDA graph replay reduces launch overhead while preserving the qualified arithmetic. Three full batches per dataset/geometry, exact diagnostics, permutations and single-record witnesses match at the coordinate-bit level. Every later shard also checks its first full batch against the canonical code at that actual support and geometry. Source-anchor search is exhaustive FP32 cosine on all 2M training vectors, with TF32 disabled and stable-ID ties; anchors are reused across methods and dimensions.')
    add('')
    add('![Insertion dose](figures/insertion-dose-cost.png)')
    add('')
    add('The dose-screen timing figure uses the uncaptured implementation for a fair step comparison. Main-layout timing uses qualified graph replay. Fit, anchor search, insertion, CPU scoring and retained storage are reported separately; accepted parent fitting is a reused cost. Exact final cumulative totals, including failed jobs and audits, are in [the final manifest](final-manifest.json).')
    add('')
    rows=[]
    for ds in NAMES:
        anchors=[read(ROOT/'anchors-2m'/ds/f'{role}.json') for role in ('dev_queries','ref_heldout','proj_8m')]
        parent_fit=read(ROOT/'fits'/f'{ds}-2000000-N2-r2_parentinsertion-s42/fit_receipt.json')
        learned_fit=read(ROOT/'fits'/f'{ds}-2000000-N2-r2_uniform3-s42/fit_receipt.json')
        rows.append([NAMES[ds],f"{learned_fit['fit_seconds']:.1f}",f"{sum(a['search_seconds'] for a in anchors)/60:.2f}",
            f"{sum(x['insertion_seconds'] for x in parent_fit['insertion'].values())/60:.2f}",
            f"{sum(x['insertion_seconds'] for x in learned_fit['insertion'].values())/60:.2f}"])
    table(['Condition','2M coordinate-fit seconds','Shared exact-anchor search minutes','Insertion-only minutes','Learned-layout insertion minutes'],rows)
    add('Each insertion column covers 4,096 queries, 1M fixed references and 8M unseen references. These are measured numerical stages, not total turnaround: loading, qualification, scoring, exports and audits add work. The [stage ledger snapshot](tables/stage-cost-snapshot.csv) includes completed and failed jobs before this report; the final manifest adds the report and closing audits. Anchor search is shared across layouts and dimensions.')
    add('')
    warm_path=ROOT/'reports/anchor-centred-readout-v1.json'
    if warm_path.exists():
        warm=read(warm_path);add('### Anchor-centred follow-up')
        add('The failed shorter-dose screen motivated a later, separately registered test: start from the same-owner anchor mean and centre the bounded parameterization there. Source anchors, objective and original owner bounds stay fixed. This changes the parameterization as well as initialization; it is an exploratory follow-up selected from the earlier dose outcomes.')
        add('')
        add('The common shorter schedule selected at 262K is '+(str(warm['selected_steps'])+' steps.' if warm['selected_steps'] is not None else 'none: no tested shorter schedule passed all four dataset/geometry cases.'))
        add('Mean-centre preprocessing is reused from the earlier screen and reported separately. The uncaptured original dose timings are not a fair speed comparison with captured follow-up timings; use a matched replay benchmark before making an end-to-end speed claim.')
        add('')
    lr=read(ROOT/'reports/anchor-step-size-readout-v1.json')
    add('### Smaller step sizes at 64 updates')
    add('The short anchor-centred trajectory sometimes lost more recall than the untouched mean. A further registered screen therefore tested initial Adam learning rates 0.005, 0.01 and 0.02 at 64 updates, keeping the objective, cosine schedule, draws and owners fixed. Each rate was qualified against canonical arithmetic, and the original 0.05 setting reproduced the frozen implementation.')
    add('')
    rows=[]
    for choice in lr['choices']:
        cases=[c for c in lr['comparisons'] if c['learning_rate']==choice['learning_rate'] and c['contrast']=='original256']
        rows.append([choice['learning_rate'],*[f"{100*min(c['budgets'][b]['ci95'][0] for c in cases):+.2f}" for b in ('B15','B250','B2000')],'pass' if choice['passed'] else 'fail'])
    table(['Initial rate','Worst B15 lower bound, pp','Worst B250 lower bound, pp','Worst B2000 lower bound, pp','All four cases'],rows)
    add('These are the worst paired lower bounds across the four dataset/geometry cases, compared with original 256-step insertion. Required bounds are −0.25 / −0.5 / −0.5 pp. The selected common rate is '+(str(lr['selected_learning_rate'])+'.' if lr['selected_learning_rate'] is not None else 'none.'))
    add('The qualification records matched captured 64/256-step timings and anchor-mean preprocessing. Quality qualification at 262K would still require a separate 2M check; these outcome-motivated screens are development evidence.')
    add('')
    add('## Deeper and adaptive owner partitions')
    rows=[]
    for ds,h in hierarchies.items():
        for p in h['promotions']:
            if p['variant']=='uniform3':continue
            c=next(c for c in h['comparisons'] if f"r2_{p['variant']}-" in c['candidate_key'] and c['contrast']=='prior_fine')
            rows.append([NAMES[ds],p['variant'],effect(c,'B15'),effect(c,'B250'),'pass' if p['passed_registered_gate'] else 'fail'])
    table(['Condition','Owner partition','B15 vs prior fine, pp [95% CI]','B250, pp [95% CI]','Small promotion gate'],rows)
    add('Each small layout uses two scalars per training point and 4,096 updates. The adaptive tree refines the most occupied training cells, starting at level 3, with a maximum depth of 6 and no more occupied leaves than uniform level 5. Exact unused leaf budgets and occupancy distributions are retained. Matched-dose level-3 comparisons are reported separately from the prior fine-coordinate control.')
    add('')
    add('Finer partitions change movement bounds, positive-edge support and occupancy-dependent negative weights together. The parameter count stays fixed. These comparisons evaluate the full partition recipe; they do not isolate an increase in representational capacity.')
    add('')
    add('![Hierarchy tradeoffs](figures/hierarchy-tradeoffs.png)')
    add('')
    add('![Hierarchy layouts](figures/hierarchy-layouts.png)')
    add('')
    add('Global retrieval and loaded-tile eligibility remain separate. Neighbor loading includes every touching leaf, including corners and unequal-depth neighbors. Coverage always uses the unrestricted source-neighbor denominator: 1 − recall = excluded truth + eligible truth missed. Adaptive retention uses the original level-3 boundary cohorts; actual leaf-boundary errors are descriptive diagnostics. Camera enlargement alone cannot change global Euclidean rankings.')
    add('')
    rows=[]
    for ds,h in hierarchies.items():
        for d in h['diagnostics']:
            v=read(ROOT/'views'/d['model']/f"z{d['level']}"/'heldout-262144/summary.json')['panels']
            insertion=d['insertion']['ref_heldout'];variant=d['model'].split('r2_')[1].rsplit('-s',1)[0]
            rows.append([NAMES[ds],variant,d['occupied_cells'],int(d['occupancy_quantiles'][-1]),
                f"{100*v['own_tile']['mean_coverage']:.1f}%",f"{100*v['neighbor_tiles']['mean_coverage']:.1f}%",
                f"{100*v['neighbor_tiles']['coverage_quantiles'][1]:.1f}%",
                f"{100*insertion['identity_fallback_rows']/insertion['rows']:.2f}%"])
    table(['Condition','Partition','Occupied leaves','Largest training leaf','Own-leaf coverage','Touching-leaf coverage','Touching-leaf coverage, 5th percentile','Reference insertion fallback'],rows)
    add('The adaptive split rule reduces the largest cell, but also removes useful source neighbors from each point’s allowed context. Fallback means no same-owner source anchor exists, so insertion preserves the parent position. These coverage and fallback measurements explain a practical loading cost; they are distinct from ranking among eligible points.')
    add('')
    add('## Isolated boundary interactions')
    add('The 2×2 study crosses local/full-graph positive edges with local/mixed negative pairs. Every batch has 1,638 positive and 14,746 negative pair evaluations, with the positive/negative total weights fixed at those values. Mixed negatives contain approximately 25% global pairs. All four fits use identical tile-only insertion. Main effects, simple effects and the interaction have paired family intervals in the retained tables.')
    add('')
    add('![Boundary factorial](figures/boundary-factorial.png)')
    add('')
    bridge=read(ROOT/'reports/boundary-strength-bridge-v1.json');rows=[]
    for ds in NAMES:
        r=read(ROOT/'reports'/f'boundary-{ds}-v1.json')
        for label in ('positive_main','global_negative_main'):
            c=next(x for x in r['factorial_contrasts'] if x['contrast']==label)
            rows.append([NAMES[ds],{'positive_main':'Full-graph positive main effect','global_negative_main':'Mixed-negative main effect'}[label],effect(c,'B15'),effect(c,'B250')])
    table(['Condition','Within-factorial contrast','B15, pp [95% CI]','B250, pp [95% CI]'],rows)
    add('Mixed negatives help within this normalized 2×2 study. That does not establish a broad improvement over the ordinary tile-only recipe: changing the total negative weight also changes the baseline. The following direct comparisons keep that distinction visible.')
    add('')
    rows=[]
    for c in bridge['comparisons']:
        rows.append([NAMES[c['dataset']],c['candidate_key'].split('r2_boundary_')[1].rsplit('-s',1)[0],effect(c,'B15'),effect(c,'B250'),effect(c,'B2000')])
    table(['Condition','Positive / negative context','B15 vs ordinary level 3','B250 vs ordinary level 3','B2000 vs ordinary level 3'],rows)
    add('Full-graph sampling also reduces exposure to within-tile positive edges at a fixed pair budget. And 25% global negative pairs carry about 67% of expected negative weight on OpenAlex and 69% on DINO before batch normalization. These results concern these particular sampling and weighting choices; they do not show that all cross-boundary interactions are unhelpful.')
    add('')
    add('## Selected follow-ups')
    rows=[]
    for r in followups:
        c=r['case'];contrast=r['decision']['primary_control'];p='projection-8000000' if c['n']==2000000 else 'heldout-262144'
        result=next(x for x in r['comparisons'] if x['contrast']==contrast and x['panel']==p)
        rows.append([c['id'],NAMES[c['dataset']],f"{c['n']:,} / {c['dimension']}D",contrast,effect(result,'B15'),effect(result,'B250'),effect(result,'B2000'),'pass' if r['decision']['passed'] else 'fail'])
    table(['Follow-up','Condition','Training rows / dimensions','Primary control','B15, pp [95% CI]','B250, pp [95% CI]','B2000, pp [95% CI]','Gate'],rows)
    add('The selected DINO hierarchy has three useful controls: the accepted parent, insertion on unchanged parent training coordinates, and the matched level-3 learned layout. Both large reference populations are shown below; the fixed 1M regression panel remains in the result tables.')
    add('')
    hierarchy_scale=next(r for r in followups if r['case']['id']=='selected-hierarchy-2m')
    rows=[]
    for c in hierarchy_scale['comparisons']:
        if c['panel']=='heldout-1000000':continue
        rows.append([{'projection-8000000':'8M unseen','mixed-10000000':'10M mixed'}[c['panel']],
            {'parent':'Accepted parent','insertion':'Insertion only','matched_fine':'Learned level 3'}[c['contrast']],
            effect(c,'B15'),effect(c,'B250'),effect(c,'B2000')])
    table(['DINO level 4','Control','B15 pp [95% CI]','B250 pp [95% CI]','B2000 pp [95% CI]'],rows)
    voxel_scale=next(r for r in followups if r['case']['id']=='openalex-voxel-insertion')
    rows=[]
    for c in voxel_scale['comparisons']:
        if c['panel']=='heldout-1000000':continue
        rows.append([{'projection-8000000':'8M unseen','mixed-10000000':'10M mixed'}[c['panel']],
            {'parent':'Accepted 3D parent','2d_insertion':'2D insertion'}[c['contrast']],
            effect(c,'B15'),effect(c,'B250'),effect(c,'B2000')])
    table(['OpenAlex 3D insertion','Control','B15 pp [95% CI]','B250 pp [95% CI]','B2000 pp [95% CI]'],rows)
    add('The 3D comparison reuses the accepted 3D parent and the same exact source-anchor cache. Its primary gate tests insertion against that 3D parent. The comparison with 2D insertion concerns the complete accepted-parent-plus-insertion systems; it is not a new fit that changes only the final cached coordinate dimension.')
    add('')
    rows=[]
    for model in sorted({v['model'] for v in viewrows if '-2000000-' in v['model']}):
        relevant={v['policy']:v for v in viewrows if v['model']==model and v['panel']=='projection-8000000'}
        if not relevant:continue
        own,neighbors=relevant['own_tile'],relevant['neighbor_tiles']
        rows.append([model.replace('openalex-denseon-2000000-','OpenAlex ').replace('monet-dino-pca768-2000000-','DINO ').replace('r2_',''),
            f"{100*own['mean_coverage']:.1f}%",f"{own['mean_eligible_count']:,.0f}",
            f"{100*neighbors['mean_coverage']:.1f}%",f"{100*neighbors['p05_coverage']:.1f}%",f"{neighbors['mean_eligible_count']:,.0f}"])
    table(['2M layout / fit seed','Own-leaf coverage','Mean own-leaf references','Touching-leaf coverage','Touching coverage, 5th percentile','Mean touching-leaf references'],rows)
    add('These counts describe the 8M unseen population under geometric tile loading. They are not a measured interactive frame rate or an on-screen point budget. Smaller loaded populations can reduce tile work while also excluding more true source neighbors; both quantities matter for the intended tiled or voxel interface.')
    add('')
    if conditional['deferred'] or extra['deferred']:add('Some optional cases were not admitted under the remaining cumulative resource reserve; their exact reasons are in the admission registrations.')
    add('Optimization-seed repeats keep the accepted parent seed and insertion draws fixed. They test sensitivity to coordinate-fit sampling, not parent-seed generalization. Follow-ups selected from these outcomes remain conditional development evidence.')
    add('')
    add('The combined DINO result motivated a separate seed-43 registration after its seed-42 scale result passed independent audit. Its primary contrast is the combined method against the accepted parent; the isolated learning contrast against insertion-only keeps the original retention requirements. It receives lower priority and a separate resource check after the originally selected follow-ups. Both seeds are reported, without choosing whichever scores higher.')
    add('')
    repeat=next(r for r in followups if r['case']['id']=='combined-dino-seed43')
    rows=[]
    for c in repeat['comparisons']:
        if c['panel']=='heldout-1000000':continue
        rows.append([{'projection-8000000':'8M unseen','mixed-10000000':'10M mixed'}[c['panel']],
            {'parent':'Accepted parent','insertion':'Insertion only','seed42':'Fit seed 42'}[c['contrast']],
            effect(c,'B15'),effect(c,'B250'),effect(c,'B2000')])
    table(['DINO level 3, fit seed 43','Control','B15 pp [95% CI]','B250 pp [95% CI]','B2000 pp [95% CI]'],rows)
    add('Seed 43 repeats the combined-method pass and the isolated-learning retention failure: its 10M B2000 lower bound against insertion-only is still below −3 pp. The seed-to-seed aggregate intervals include zero, but supported-cohort retention is not established in that secondary comparison. This is evidence that the aggregate gain repeats, not an equivalence claim for every cohort.')
    add('')
    add('## Numerical correction and tile contract')
    add('A stronger 262K witness found row-position dependence in the original CUDA reductions. Explicit fixed-order per-point sums now qualify permutation/single-record invariance. Recomputed 256-step B15 changes by +0.037 pp on OpenAlex and −0.076 pp on DINO relative to the saved first-round coordinate method. Some individual coordinate differences are much larger than the average; both versions retain their original owner cells. The first-round stored layouts and scores are preserved, and the new round consistently uses the corrected arithmetic.')
    add('')
    add('Training deltas are independently reconstructed in NumPy FP64. Tile payloads store a role-row index, face-relative offsets and explicit owner ancestry; the manifest binds the original stable-ID arrays used for identity lookup. These arrays remain a dependency of the export. Independent readers check every exported record, reconstruct its original coordinate bits and verify the parent bounds. Large exports cover the exact 10M training-plus-projection population with no lost/duplicated IDs or ghost copies. Panning reads stored positions; it does not rerun insertion. Smooth transition quality was not an advancement requirement.')
    add('')
    add('The earlier [adaptive-grid and simulation review](/home/enjalot/code/latent-labs/research/reviews/2026-10-19-adaptive-grids-and-zoom-conditioned-basemaps.md) motivated the separation of ownership, interactions and visibility. This experiment tests specific fixed-owner objectives and occupancy rules; it does not establish a general result about every hierarchy, bandwidth or simulation-inspired method.')
    add('')
    add('## Evidence and limits')
    add('All results are from exposed development queries. The 2M primary comparisons have one fixed parent/optimization seed per condition; intervals resample query-identity families and are conditional, pointwise intervals. They do not correct for the many explored variants or provide fresh confirmation. Negative or unsupported cohorts remain in the tables. Numerical failures and cancelled-before-start scheduling replacements remain in the ledger.')
    add('')
    add('## What to carry forward')
    for recommendation in research_decision['recommendations']:add('- '+recommendation)
    add('')
    for label,path in [('Absolute scores','tables/absolute-scores.csv'),('Paired effects','tables/paired-effects.csv'),('Cohorts','tables/cohorts.csv'),('Boundary factorial contrasts','tables/factorial-contrasts.csv'),('Model costs','tables/models-and-costs.csv'),('Stage cost snapshot','tables/stage-cost-snapshot.csv'),('Viewport coverage and ranking','tables/viewport-coverage.csv')]:add(f'- [{label}]({path})')
    add(f'- [Independent numerical audit]({ROOT}/reports/numerical-final-v1.json)')
    add(f'- [Process notebook]({LABS}/logs/process/2026-10-22_tile-insertion-round2.md)')
    p=out/'README.md';assert not p.exists();p.write_text('\n'.join(text)+'\n')
    write(out/'report-manifest.json',dict(status='complete',report=bind(p),tables=tables,
        figures=bind(out/'figures/manifest.json'),numerical_audit=bind(ROOT/'reports/numerical-final-v1.json'),
        research_decision=bind(ROOT/'reports/research-decision-v1.json'),
        source_reports=[bind(p) for p in reports],source=bind(Path(__file__)),completed_utc=now()))
    print('Research delivery written',p,flush=True)

if __name__=='__main__':run()
