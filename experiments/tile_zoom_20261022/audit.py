"""Independent numerical arithmetic, provenance and campaign cost audits."""
from __future__ import annotations
import ast
import functools
import sys
from datetime import datetime
import numpy as np
from .common import *

def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-12,rtol=1e-12,equal_nan=True)

def bound(rec):
    assert bind(rec['path'])=={k:rec[k] for k in ('path','sha256')}
    return np.load(rec['path'],allow_pickle=False)

def score_arithmetic(p):
    s=read(p);assert s['status']=='complete';a={k:bound(v) for k,v in s['arrays'].items()}
    offsets=a['truth_offsets'];weights=a['truth_weights'];rank=a['rank_strictly_closer'];ties=a['rank_tie_count']
    nq=len(offsets)-1;which=np.repeat(np.arange(nq),np.diff(offsets));valid=rank>=0
    assert len(which)==len(weights) and (weights>0).all() and (ties[valid]>0).all()
    close(np.bincount(which,weights,minlength=nq),15)
    coverage=np.bincount(which[valid],weights[valid],minlength=nq)/15
    close(a['coverage'],coverage)
    recalled=np.zeros_like(a['recall'])
    for j in range(recalled.shape[1]):
        available=a['actual_budget'][which[valid],j]-rank[valid]
        fraction=np.maximum(0,np.minimum(1,available/ties[valid]))
        recalled[:,j]=np.bincount(which[valid],weights[valid]*fraction,minlength=nq)/15
    close(a['recall'],recalled);close(a['excluded_mass'],1-coverage)
    close(a['eligible_but_missed'],coverage[:,None]-recalled)
    mask=coverage>0;close(a['conditional_recall'][mask],recalled[mask]/coverage[mask,None])
    assert np.isnan(a['conditional_recall'][~mask]).all()
    full=a['full_reference_count_after_self_exclusion']
    wanted=np.column_stack([np.full(nq,b,np.int64) for b in (15,250,2000)]+
        [np.floor(full*f+.5).astype(np.int64) for f in (.0001,.001,.01)])
    np.testing.assert_array_equal(a['requested_budget'],wanted)
    np.testing.assert_array_equal(a['actual_budget'],np.minimum(wanted,a['eligible_reference_count'][:,None]))
    close(s['score']['mean_coverage'],coverage.mean())
    for j,label in enumerate(a['budget_labels']):
        row=s['score']['budgets'][str(label)];close(row['mean_recall'],recalled[:,j].mean())
        for name,q in [('p05_recall',.05),('p50_recall',.5),('p95_recall',.95)]:close(row[name],np.quantile(recalled[:,j],q))
    if 'identity' in s:
        identity=s['identity'];assert bind(identity['truth']['path'])==identity['truth'];assert bind(identity['fit']['path'])==identity['fit']
        selection=bound(s['query_selection'])
        assert len(selection)==nq and nq==(1024 if identity['training_rows']==65536 else 4096)
        assert s['global_eligibility'] and s['scalar_ranks_and_top15_passed'];close(coverage,1)
    else:
        assert s['query_role']=='fitted_train_prefix4096' and nq==4096 and s['full_reference_rank_witnesses']==8
        assert bind(s['fit']['path'])==s['fit'];assert bind(s['truth']['path'])==s['truth']
    return dict(score=bind(p),queries=nq,all_saved_arrays_rehashed=True,all_weighted_tie_credits_replayed=True,
        full_truth_denominator=15,actual_budget_rounding_and_clipping_replayed=True)

@functools.lru_cache(maxsize=12)
def draw_counts(n):
    random=np.random.default_rng(20261019)
    chosen=random.integers(0,n,size=(2000,n))
    counts=np.zeros((2000,n),np.int16 if n<32768 else np.int32)
    for i,row in enumerate(chosen):counts[i]=np.bincount(row,minlength=n)
    return counts

def interval(values,groups):
    unique,ix=np.unique(groups,return_inverse=True);n=len(unique)
    totals=np.bincount(ix,weights=values,minlength=n);sizes=np.bincount(ix,minlength=n)
    frequency=draw_counts(n)
    # Independent frequency-weight formulation of the family bootstrap.
    samples=(frequency@totals)/(frequency@sizes)
    return np.quantile(samples,[.025,.975])

@functools.lru_cache(maxsize=64)
def comparison_arrays(path):
    s=read(path);return s,bound(s['arrays']['recall']),bound(s['arrays']['budget_labels']),bound(s['query_selection'])

def cohort_labels(dataset,n,dimension,level,selected):
    from .sources import catalog
    from .project import coordinates,parent_path
    c=catalog()[dataset];labels={k:bound(rec['labels'])[selected].astype(str) for k,rec in c['cohorts'].items() if k!='year_raw'}
    fit=read(parent_path(dataset,n,dimension));train=coordinates(fit,'train_2m');q=coordinates(fit,'dev_queries')[selected]
    if 'grid' in fit:grid=fit['grid']
    else:
        from .tiles import grid_from_training
        grid=grid_from_training(train)
    width=grid['root_width']/2**(level or 3);offset=np.asarray(grid['origin'])/width
    own=lambda a:np.floor(np.asarray(a,np.float64)/width).astype(np.int64)-offset.astype(np.int64)
    qo=own(q);local=(q-(np.asarray(grid['origin'])+qo*width))/width
    margin=np.minimum(local,1-local).min(axis=1)
    labels['boundary_5pct']=np.where(margin<.05,'boundary','interior')
    cells,counts=np.unique(own(train),axis=0,return_counts=True);lookup=dict(zip(map(tuple,cells),counts))
    population=np.array([lookup.get(tuple(cell),0) for cell in qo])
    labels['training_owner_occupancy']=np.select([population==0,population<32,population<128,population<512],
        ['empty','1-31','32-127','128-511'],default='512+')
    return labels

def comparison_arithmetic(v):
    from .sources import catalog
    for name in ('candidate','control'):assert bind(v[name]['path'])==v[name]
    sa,a,labels,selected=comparison_arrays(v['candidate']['path'])
    sb,b,other,selected_b=comparison_arrays(v['control']['path'])
    np.testing.assert_array_equal(labels,other);np.testing.assert_array_equal(selected,selected_b)
    assert sa['identity']['truth']==sb['identity']['truth']
    groups=bound(catalog()[v['dataset']]['query_roles']['dev_queries']['groups'])[selected]
    assert v['family_count']==len(np.unique(groups)) and v['query_count']==len(groups)
    difference=a-b
    for j,label in enumerate(labels):
        actual=v['budgets'][str(label)];close(actual['candidate'],a[:,j].mean());close(actual['control'],b[:,j].mean())
        close(actual['difference'],difference[:,j].mean());close(actual['ci95'],interval(difference[:,j],groups))
    j=list(labels).index('B250');zeros=(a[:,j]==0).astype(float)-(b[:,j]==0).astype(float)
    close(v['zero_b250']['difference'],zeros.mean());close(v['zero_b250']['ci95'],interval(zeros,groups))
    fit=read(sa['identity']['fit']['path'])
    cohorts=cohort_labels(v['dataset'],v['training_rows'],fit['binding']['dimension'],v['candidate_level'],selected)
    for row in v['cohorts']:
        mask=cohorts[row['field']]==row['label'];count=len(np.unique(groups[mask]))
        assert row['queries']==mask.sum() and row['families']==count and row['supported']==(count>=30)
        close(row['b250_difference'],difference[mask,j].mean())
        if row['supported']:close(row['ci95'],interval(difference[mask,j],groups[mask]))
    retention=dict(b2000_lower_at_least_minus_3pp=v['budgets']['B2000']['ci95'][0]>=-.03,
        flat_replacement_b2000_lower_at_least_minus_1pp=v['budgets']['B2000']['ci95'][0]>=-.01,
        supported_cohort_b250_lower_at_least_minus_3pp=all(c['ci95'][0]>=-.03 for c in v['cohorts'] if c['supported']),
        zero_b250_upper_at_most_2pp=v['zero_b250']['ci95'][1]<=.02)
    assert retention==v['retention']
    if 'benefit_passed' in v:
        effect=v['budgets']['B15' if v['candidate_level']==3 else 'B250']
        assert v['benefit_passed']==(effect['difference']>=v['benefit_threshold'] and effect['ci95'][0]>0)
    return dict(candidate=v['candidate_key'],control=v['control_key'],level=v['candidate_level'],panel=v['panel'],
        budgets_replayed=len(labels),cohorts_replayed=len(v['cohorts']),independent_frequency_bootstrap=True)

def numerical(output):
    scores=[];comparisons=[]
    for p in sorted((ROOT/'scores').glob('*/z*/*/summary.json')):
        scores.append(score_arithmetic(p))
    paths=list((ROOT/'comparisons').glob('*/*.json'))
    paths += [ROOT/'reports'/name for name in ('small65k-mechanism-readout-v1.json','small65k-feature-reuse-readout-v1.json','coordinate-teacher-readout-v1.json','coordinate-teacher262-readout-v1.json','coordinate-insertion-control-readout-v1.json','openalex-parent-dimension-contrast-v1.json') if (ROOT/'reports'/name).exists()]
    def walk(value):
        if isinstance(value,dict):
            if 'candidate_key' in value and 'control_key' in value and 'budgets' in value:
                comparisons.append(comparison_arithmetic(value))
            else:
                for child in value.values():walk(child)
        elif isinstance(value,list):
            for child in value:walk(child)
    for p in paths:walk(read(p))
    write(ROOT/'reports'/output,dict(status='passed',scores=scores,comparisons=comparisons,
        comparison_files=[bind(p) for p in paths],all_current_scores_and_comparisons_covered=True,
        completed_utc=now(),sealed_test_opened=False))
    print('numeric audit passed',len(scores),'scores',len(comparisons),'comparisons')

def import_closure(snapshot,module):
    files=snapshot['files'];pending=[module];seen=set();paths=set()
    def resolve(name):
        for p in (name.replace('.','/')+'.py',name.replace('.','/')+'/__init__.py'):
            if p in files:return p
    while pending:
        name=pending.pop()
        if name in seen:continue
        seen.add(name);p=resolve(name)
        if not p:continue
        paths.add(p);tree=ast.parse((Path(snapshot['object_directory'])/files[p]).read_text())
        package=name.split('.') if p.endswith('/__init__.py') else name.split('.')[:-1]
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):pending.extend(a.name for a in node.names)
            elif isinstance(node,ast.ImportFrom):
                base='.'.join(package[:len(package)-node.level+1]+([node.module] if node.module else [])) if node.level else (node.module or '')
                pending.append(base);pending.extend(base+'.'+a.name for a in node.names if a.name!='*')
            elif isinstance(node,ast.Call) and node.args and isinstance(node.args[0],ast.Constant) and isinstance(node.args[0].value,str):
                if (isinstance(node.func,ast.Name) and node.func.id=='__import__') or (isinstance(node.func,ast.Attribute) and node.func.attr=='import_module'):
                    pending.append(node.args[0].value)
    return paths

def provenance(output):
    rows=[];flags=[]
    for rp in sorted((ROOT/'jobs').glob('*/receipt.json')):
        r=read(rp);sp=read(rp.with_name('state.json'))['spec'];before=read(r['source_snapshot_before']['path'])
        import hashlib,json
        expected_identity=hashlib.sha256(json.dumps(before['files'],sort_keys=True).encode()).hexdigest()
        assert before['identity_sha256']==r['source_snapshot_before']['identity_sha256']==expected_identity
        args=sp['argv'];module=args[args.index('-m')+1] if '-m' in args else None
        used=import_closure(before,module) if module else set()
        changed=set(r.get('source_files_changed_during_job',[]));overlap=sorted(used&changed)
        for p in used:assert sha(Path(before['object_directory'])/before['files'][p])==before['files'][p]
        row=dict(job=r['id'],status=r['status'],entrypoint=module,source_snapshot=r['source_snapshot_before'],
            static_import_closure_files=len(used),changed_files=sorted(changed),changed_potential_dependencies=overlap)
        rows.append(row)
        if overlap:flags.append(row)
    write(ROOT/'reports'/output,dict(status='needs_source_review' if flags else 'passed',jobs=rows,
        changed_dependency_jobs=flags,scope='AST import closure, including literal dynamic imports; potential imports conservative',completed_utc=now()))
    print('provenance',len(rows),'jobs',len(flags),'potential changed-dependency jobs')

def cost(output):
    from .scheduler import disk_used,alive
    contract=read(ROOT/'campaign.json');rows=[];running=[];interrupted=[]
    for p in sorted((ROOT/'jobs').glob('*/state.json')):
        s=read(p);rp=p.with_name('receipt.json')
        if rp.exists():
            r=read(rp);rows.append(dict(id=r['id'],status=r['status'],wall_seconds=r['wall_seconds'],
                GPU_job_seconds=r['gpu_stage_seconds'],CPU_seconds=r['cpu_seconds'],receipt=bind(rp),
                peak_RSS_bytes=r['peak_sampled_rss_bytes'],peak_VRAM_bytes=r['peak_sampled_vram_bytes'],
                reason=r.get('reason'),started_utc=r['started_utc'],ended_utc=r['ended_utc'],is_fit=s['spec'].get('is_fit',False)))
        elif s['status']=='running':
            item=dict(id=s['id'],spec=s['spec'],elapsed_seconds=s.get('elapsed_seconds',0))
            if alive(s.get('child',{})) or alive(s.get('controller',{})):running.append(item)
            else:interrupted.append(item)
    gpu=sum(r['GPU_job_seconds'] for r in rows);cpu=sum(r['CPU_seconds'] for r in rows)
    allocated=disk_used(ROOT)
    write(ROOT/'reports'/output,dict(status='snapshot',completed_utc=now(),jobs=rows,active=running,
        interrupted_without_receipt=interrupted,failed_jobs_included=True,
        totals=dict(GPU_job_hours=gpu/3600,CPU_core_hours=cpu/3600,allocated_GiB=allocated/1024**3),
        caps=dict(GPU_job_hours=8,CPU_core_hours=120,allocated_GiB=15),
        reused_parent_fit_cost='sunk, not counted in new campaign; bound historical receipts retained',
        campaign=bind(ROOT/'campaign.json')))
    print('cost snapshot',gpu/3600,cpu/3600,allocated/1024**3,'active',len(running))

if __name__=='__main__':
    mode,output=sys.argv[1:]
    {'numeric':numerical,'provenance':provenance,'cost':cost}[mode](output)
