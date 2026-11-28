"""Paired scalar reporting from saved profiles, including target selection."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,json
import numpy as np
from .io import read,write,bind,clean,load
from .scoring import METRICS,metric_matrix,paired_intervals

def measurement_report(root,roster,spec):
    root=Path(root);doc=Path(spec['doc']);out=root/'reports/measurement';out.mkdir(parents=True,exist_ok=True)
    records={};matrices={};samples={};exposure={ds:read(root/'verification'/f'exposure-{ds}.json')['records'] for ds in roster['data']}
    for ds,data in roster['data'].items():
        q=np.load(data['query_pack']['path'])
        items=[p for p in roster['profiles'] if p['dataset']==ds]
        matrix=[];keys=[]
        for item in items:
            key=f'{ds}/{item["arm"]}/{item["references"]}';p=root/'scores'/ds/f'{item["arm"]}-{item["references"]}'/'per-query.npz';a=np.load(p)
            assert np.array_equal(a['query_ids'],q['ids']) and np.array_equal(a['query_families'],q['families'])
            m=metric_matrix(a)[:4096];matrices[key]=m;matrix.append(m);keys.append(key)
        point,ci,bs,digest=paired_intervals(np.concatenate(matrix,axis=1),q['families'][:4096],ds)
        for i,key in enumerate(keys):
            lo=i*len(METRICS);hi=lo+len(METRICS);samples[key]=bs[:,lo:hi]
            records[key]={metric:dict(point=float(point[lo+j]),ci95=ci[:,lo+j].tolist()) for j,metric in enumerate(METRICS)}
        np.savez_compressed(out/f'{ds}-bootstrap.npz',samples=bs,keys=np.array(keys),metrics=np.array(METRICS))
        write(out/f'{ds}-bootstrap.json',dict(draw_sha256=digest,replicates=8192,keys=keys,metrics=METRICS))
    families=sorted(set(m['family'] for m in roster['maps']));utilities={}
    for family in families:
        items=[m for m in roster['maps'] if m['family']==family]
        eligible=len(items)==2 and {m['dataset'] for m in items}==set(roster['data']) and all(exposure[m['dataset']][m['arm']]['eligible_for_common_target'] for m in items)
        values=[]
        for m in items:
            for n in [2000000,4000000]:
                x=records[f'{m["dataset"]}/{m["arm"]}/{n}'];values.append(sum(x[k]['point'] for k in ['R0.1%','R1%','R10%'])/3)
        b=sum(m['package_tie_bytes'] if isinstance(m['package_tie_bytes'],int) else np.inf for m in items)
        utilities[family]=dict(point=float(np.mean(values)),eligible=eligible,dimension=items[0]['dimension'],package_tie_bytes=b)
    candidates=[k for k,v in utilities.items() if v['eligible']]
    if not candidates:raise ValueError('No certified common target; GPU work remains inadmissible')
    best=max(utilities[k]['point'] for k in candidates);tied=[k for k in candidates if best-utilities[k]['point']<=1e-12]
    selected=min(tied,key=lambda k:(utilities[k]['dimension'],utilities[k]['package_tie_bytes'],k))
    contrasts={}
    pairs=[]
    for ds in roster['data']:
        for n in [2000000,4000000]:
            for m in [m for m in roster['maps'] if m['dataset']==ds and m['arm']!=selected]:pairs.append((f'{ds}/{m["arm"]}/{n}',f'{ds}/{selected}/{n}'))
            for arm in ['DENSE','P1_U1','P16_U16','P64_U8']:pairs.append((f'{ds}/{arm}_L16/{n}',f'{ds}/{arm}_L64/{n}'))
            for w in [1024,2048]:pairs.append((f'{ds}/UC_W{w}_D3/{n}',f'{ds}/UC_W{w}_D2/{n}'))
    for left,right in dict.fromkeys(pairs):
        diff=samples[left]-samples[right];point=(matrices[left]-matrices[right]).mean(0);ci=np.sort(diff,axis=0)[[204,7987]]
        contrasts[left+'--minus--'+right]={k:dict(point=float(point[j]),ci95=ci[:,j].tolist()) for j,k in enumerate(METRICS)}
    write(out/'summary.json',clean(dict(selected_common_target=selected,selection_utility=utilities,records=records,contrasts=contrasts,exposure=exposure,scope='Pointwise paired family intervals conditional on fixed fits and exposed target selection. Utility is not uniform dominance.')))
    csvpath=doc/'experiments/measurement-all-metrics.csv'
    with csvpath.open('w') as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(['kind','profile_or_contrast','metric','point_fraction','lower95_fraction','upper95_fraction'])
        for kind,group in [('absolute',records),('contrast',contrasts)]:
            for key,vals in group.items():
                for metric,v in vals.items():w.writerow([kind,key,metric,v['point'],*v['ci95']])
    def cell(v):return f'{v["point"]*100:.3f} [{v["ci95"][0]*100:.3f}, {v["ci95"][1]*100:.3f}]'
    lines=['# M1 — existing maps as coarse maps','', 'CPU-only measurement. Primary scope: global visibility,4096 exposed development families, original mass-15 cosine truth and two reference tiers. Metric tables below use percentages with pointwise95% paired-family intervals, conditional on fixed fits and exposed selection. Selection utility is a0–1 fraction, not a percentage. Intervals are not adjusted for target selection.','',f'**Registered common-target selection: {selected}.** Selection uses the equally weighted mean of R0.1%,R1% andR10% over both sources/tiers. It is a target choice, not a claim that every metric improves.','', '| Family | Selection utility | Eligible |', '| --- | ---: | --- |']
    for k,v in sorted(utilities.items(),key=lambda kv:-kv[1]['point']):
        label=k+' (OpenAlex-only context; not common utility)' if k=='BENCH_D3' else k
        lines.append(f'| {label} | {v["point"]:.6f} | {v["eligible"]} |')
    lines+=['','Metric leaders among certified common-target candidates (point estimates; ties are not superiority claims):','', '| Dataset / references | R0.1% leader | R1% leader | Lowest Tail10% |','| --- | --- | --- | --- |']
    for ds in roster['data']:
        for n in [2000000,4000000]:
            leaders=[]
            for metric in ['R0.1%','R1%','tail10%']:
                key=min(candidates,key=lambda k:records[f'{ds}/{k}/{n}'][metric]['point']*(1 if metric=='tail10%' else -1))
                leaders.append(key)
            lines.append(f'| {ds} / {n:,} | '+ ' | '.join(leaders)+' |')
    for ds in roster['data']:
        for n in [2000000,4000000]:
            lines+=['',f'## {ds} — {n:,} references','', '| Map | R0.1% | R1% | Tail10% (lower is better) | B2000 |', '| --- | ---: | ---: | ---: | ---: |']
            for m in [m for m in roster['maps'] if m['dataset']==ds]:
                r=records[f'{ds}/{m["arm"]}/{n}'];lines.append('| '+m['arm']+' | '+' | '.join(cell(r[k]) for k in ['R0.1%','R1%','tail10%','B2000'])+' |')
            lines+=['',f'Paired differences from {selected}, percentage points:','', '| Map minus selected | R0.1% | R1% | Tail10% |', '| --- | ---: | ---: | ---: |']
            for m in [m for m in roster['maps'] if m['dataset']==ds and m['arm']!=selected]:
                v=contrasts[f'{ds}/{m["arm"]}/{n}--minus--{ds}/{selected}/{n}'];lines.append('| '+m['arm']+' | '+' | '.join(cell(v[k]) for k in ['R0.1%','R1%','tail10%'])+' |')
    lines+=['','## Full metrics, exposures and limits','', 'P1_U1 denotes the exact fresh C2 learned-routing reproduction from compact2. L16 and L64 are its coarse and fine outputs.','', '[Every six-budget metric, tail and registered paired contrast](measurement-all-metrics.csv). Per-query profiles retain all6656 query rows, original panel means, exact rank/tie arrays and inverse90 fractions. The report artifact retains secondary severe-tail incidence and all absolute/paired scalar intervals.','', 'Inherited teachers have2M or4M support; new students will retain2M. Comparison does not isolate support, architecture or optimization. Global projections use the declared CPUFP32 realization; saved dense/student coordinates are unchanged. MONET retains inherited6M PCA exposure; upstream encoder exposure is unknown. Benchmark3D exists only for OpenAlex in this roster and is context, not a common target candidate.','', 'Training exposure reconciliation:','', '| Dataset | Map | Dev training IDs | Dev training families | Reference training families at2M /4M |', '| --- | --- | ---: | ---: | --- |']
    for ds,rows in exposure.items():
        for arm,v in rows.items():lines.append(f'| {ds} | {arm} | {v["development_training_ids"]} | {v["development_training_families"]} | {v["reference_training_families"]["2000000"]} / {v["reference_training_families"]["4000000"]} |')
    lines+=['',f'Artifact summary: `gsv:{out}/summary.json`. Post-run arithmetic checks, scientific interpretation, review and commits are separate gates. No GPU work is admitted by generating this page.','']
    (doc/'experiments/measurement-learning.md').write_text('\n'.join(lines))
