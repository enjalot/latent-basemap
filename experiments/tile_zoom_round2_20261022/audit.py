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
    width=grid['root_width']/2**(3 if level==6 else (level or 3));offset=np.asarray(grid['origin'])/width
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

def factorial_arithmetic(v):
    from .sources import catalog
    arrays={};selection=None;labels=None;dataset=None
    for name,rec in v['scores'].items():
        assert bind(rec['path'])==rec
        s,a,b,selected=comparison_arrays(rec['path'])
        if selection is not None:np.testing.assert_array_equal(selection,selected);np.testing.assert_array_equal(labels,b)
        selection=selected;labels=b;arrays[name]=a;dataset=s['identity']['dataset']
    groups=bound(catalog()[dataset]['query_roles']['dev_queries']['groups'])[selection]
    difference=sum(v['coefficients'][name]*a for name,a in arrays.items())
    for j,b in enumerate(labels):
        close(v['budgets'][str(b)]['difference'],difference[:,j].mean())
        close(v['budgets'][str(b)]['ci95'],interval(difference[:,j],groups))
    return dict(contrast=v['contrast'],dataset=dataset,independent_frequency_bootstrap=True)

def hierarchy_diagnostic_arithmetic(v):
    from .sources import catalog
    from .project import coordinates,parent_path,parent_key
    from .geometry import Geometry
    key=v['model'];fit=read(ROOT/'fits'/key/'fit_receipt.json');ds=fit['binding']['dataset'];n=fit['binding']['train_rows']
    g=read(fit['geometry']['path']);z=g['level'];geo=Geometry(g['grid'],z,g['tree']);parent=read(parent_path(ds,n))
    to,_,_=geo.route(coordinates(parent,'train_2m'));q=coordinates(parent,'dev_queries');qo,lo,_=geo.route(q)
    _,a,labels,selected=comparison_arrays(str(ROOT/'scores'/key/f'z{z}'/'heldout-262144/summary.json'))
    _,b,_,_=comparison_arrays(str(ROOT/'scores'/parent_key(ds,n)/'z0/heldout-262144/summary.json'))
    groups=bound(catalog()[ds]['query_roles']['dev_queries']['groups'])[selected]
    width=g['grid']['root_width']/np.exp2(qo[:,0].astype(np.float64));u=(q.astype(np.float64)-lo)/width[:,None]
    boundary=np.minimum(u,1-u).min(1)<.05;cells,counts=np.unique(to,axis=0,return_counts=True);lookup=dict(zip(map(tuple,cells),counts))
    occupancy=np.array([lookup.get(tuple(c),0) for c in qo]);olabel=np.select([occupancy==0,occupancy<32,occupancy<128,occupancy<512],['empty','1-31','32-127','128-511'],default='512+')
    choices={'actual_boundary_5pct':np.where(boundary,'boundary','interior'),'leaf_depth':qo[:,0].astype(str),'training_occupancy':olabel}
    view=read(v['view']['path']);own=bound(view['panels']['own_tile']['arrays']['coverage']);neighbor=bound(view['panels']['neighbor_tiles']['arrays']['coverage'])
    for row in v['cohorts']:
        mask=choices[row['field']]==row['label'];families=len(np.unique(groups[mask]))
        assert row['queries']==int(mask.sum()) and row['families']==families and row['supported']==(families>=30)
        close(row['own_leaf_coverage'],own[mask].mean());close(row['neighbor_leaf_coverage'],neighbor[mask].mean())
        for j,budget in enumerate(labels[:3]):
            r=row['budgets'][str(budget)];delta=a[mask,j]-b[mask,j]
            close(r['candidate'],a[mask,j].mean());close(r['parent'],b[mask,j].mean());close(r['difference'],delta.mean())
            if row['supported']:close(r['ci95'],interval(delta,groups[mask]))
            else:assert r['ci95'] is None
    return dict(model=key,cohorts=len(v['cohorts']),independent_frequency_bootstrap=True)

def decision_arithmetic(report,path):
    def retained(c):
        return all(c['retention'][k] for k in ('b2000_lower_at_least_minus_3pp','supported_cohort_b250_lower_at_least_minus_3pp','zero_b250_upper_at_most_2pp'))
    def benefit(c,t):return c['budgets']['B15']['difference']>=t and c['budgets']['B15']['ci95'][0]>0
    if path.name=='insertion-dose-readout-v1.json':
        assert len(report['dose_comparisons'])==12 and len(report['parent_comparisons'])==16
        choices=[]
        for step in (0,16,64):
            rows=[c for c in report['dose_comparisons'] if c['steps']==step];assert len(rows)==4
            ok=all(c['budgets'][b]['ci95'][0]>=m for c in rows for b,m in report['dose_tolerances'].items())
            choices.append(dict(steps=step,passes=ok))
        assert choices==report['choices'];passing=[c['steps'] for c in choices if c['passes']]
        assert report['selected_steps']==(min(passing) if passing else 256)
    elif path.name=='anchor-centred-readout-v1.json':
        choices=[]
        for step in (16,64):
            rows=[c for c in report['comparisons'] if c['steps']==step and c['contrast']=='original256'];assert len(rows)==4
            passed=all(c['budgets'][b]['ci95'][0]>=margin for c in rows for b,margin in report['common_tolerances'].items())
            choices.append(dict(steps=step,passed=passed))
        assert choices==report['choices'];passing=[c['steps'] for c in choices if c['passed']]
        assert report['selected_steps']==(min(passing) if passing else None)
    elif path.name=='anchor-step-size-readout-v1.json':
        choices=[]
        for rate in (.005,.01,.02):
            rows=[c for c in report['comparisons'] if c['learning_rate']==rate and c['contrast']=='original256'];assert len(rows)==4
            passed=all(c['budgets'][b]['ci95'][0]>=margin for c in rows for b,margin in report['common_tolerances'].items())
            choices.append(dict(learning_rate=rate,passed=passed))
        assert choices==report['choices'];passing=[c['learning_rate'] for c in choices if c['passed']]
        assert report['selected_learning_rate']==(min(passing) if passing else None)
    elif path.name.startswith('large-'):
        assert len(report['comparisons'])==9
        for label,v in report['decisions'].items():
            a=next(c for c in report['comparisons'] if c['contrast']==label and c['panel']=='projection-8000000')
            b=next(c for c in report['comparisons'] if c['contrast']==label and c['panel']=='mixed-10000000')
            assert v['primary_benefit_passed']==benefit(a,.005) and v['retention_8m']==retained(a) and v['retention_10m']==retained(b)
            assert v['passed']==(benefit(a,.005) and retained(a) and retained(b))
    elif path.name.startswith('hierarchy-') and 'promotions' in report:
        for v in report['promotions']:
            c=next(c for c in report['comparisons'] if ('r2_'+v['variant']+'-') in c['candidate_key'] and c['contrast']=='prior_fine')
            assert v['passed_registered_gate']==(v['variant']!='uniform3' and benefit(c,.01) and retained(c))
        good=[v for v in report['promotions'] if v['passed_registered_gate']]
        expected=max(good,key=lambda x:(x['gain_over_prior_fine'],x['variant']))['variant'] if good else None
        assert report['best_passing_variant']==expected
    elif path.name.startswith('conditional-') and 'decision' in report:
        n=report['case']['n'];panels=['projection-8000000','mixed-10000000'] if n==2000000 else ['heldout-262144']
        decisions=[report['decision']]
        if 'isolated_learning_decision' in report:decisions.append(report['isolated_learning_decision'])
        for v in decisions:
            a=next(c for c in report['comparisons'] if c['contrast']==v['primary_control'] and c['panel']==panels[0])
            rows=[c for c in report['comparisons'] if c['contrast']==v['primary_control'] and c['panel'] in panels]
            assert v['benefit_passed']==benefit(a,.005 if n==2000000 else .01)
            assert v['retention_passed']==all(retained(c) for c in rows)
            assert v['passed']==(v['benefit_passed'] and v['retention_passed'])
    return dict(report=bind(path),decision_logic_replayed=True)

def numerical(output):
    scores=[];comparisons=[]
    for p in sorted((ROOT/'scores').glob('*/z*/*/summary.json')):
        scores.append(score_arithmetic(p))
    paths=[p for p in sorted((ROOT/'reports').glob('*.json')) if any(p.name.startswith(x) for x in ('insertion-dose-readout','insertion-numerics-impact','anchor-centred-readout','anchor-step-size-readout','large-','hierarchy-','boundary-','conditional-'))]
    factorial=[];hierarchy_diagnostics=[]
    def walk(value):
        if isinstance(value,dict):
            if 'model' in value and 'cohorts' in value and 'actual_owners_from_training_only_tree' in value:
                hierarchy_diagnostics.append(hierarchy_diagnostic_arithmetic(value))
            if 'coefficients' in value and 'scores' in value and 'budgets' in value:
                factorial.append(factorial_arithmetic(value))
            if 'candidate_key' in value and 'control_key' in value and 'budgets' in value:
                comparisons.append(comparison_arithmetic(value))
            else:
                for child in value.values():walk(child)
        elif isinstance(value,list):
            for child in value:walk(child)
    decisions=[]
    for p in paths:
        report=read(p);walk(report);decisions.append(decision_arithmetic(report,p))
    write(ROOT/'reports'/output,dict(status='passed',scores=scores,comparisons=comparisons,factorial_contrasts=factorial,hierarchy_diagnostics=hierarchy_diagnostics,decisions=decisions,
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
        caps=contract['cumulative_caps'],carried_costs=contract['carried_costs'],
        cumulative_totals=dict(GPU_job_hours=gpu/3600+contract['carried_costs']['GPU_job_hours'],CPU_core_hours=cpu/3600+contract['carried_costs']['CPU_core_hours'],allocated_GiB=(allocated+contract['carried_costs']['allocated_bytes_at_restart'])/1024**3),
        reused_parent_fit_cost='sunk, not counted in new campaign; bound historical receipts retained',
        campaign=bind(ROOT/'campaign.json')))
    print('cost snapshot',gpu/3600,cpu/3600,allocated/1024**3,'active',len(running))

if __name__=='__main__':
    mode,output=sys.argv[1:]
    {'numeric':numerical,'provenance':provenance,'cost':cost}[mode](output)
