"""Readable completeness table from the current metadata-only inventory."""
from .common import *
import csv
import io


def run():
    inventory_path=ROOT/'reports/campaign-inventory-v3-latest.json'
    if not inventory_path.exists():inventory_path=ROOT/'reports/campaign-inventory-v2-latest.json'
    latest=read(inventory_path)['inventory']
    assert bind(latest['path'])==latest; inventory=read(latest['path'])
    active={}
    for entry in inventory['active_jobs']:
        state=read(ROOT/'jobs'/entry['id']/'state.json')
        active[entry['id']]=state['spec']
    rows=[]
    for cell in inventory['benchmark_conditions']:
        prefix='bench4m-'+cell['dataset']+'-'+cell['method']+'-'
        matching={name:spec for name,spec in active.items() if name.startswith(prefix)}
        complete=cell['complete_score_panels']; total=cell['expected_score_panels']
        if complete==total: status=f'Scored {complete}/{total}'
        elif any(spec['is_fit'] for spec in matching.values()): status='Fitting'
        elif cell['fit_status']!='complete': status='Awaiting fit'
        elif cell['fit_review_status']!='passed': status='Fit done; review pending'
        elif (any('projection' in name for name in matching)
              or any(name.startswith('projection-piece-'+cell['dataset']+'-'+cell['method']+'-')
                     for name in active)): status='Projecting'
        elif cell['projection_status'] not in ['complete','included_in_neural_fit']: status='Awaiting projection'
        else: status=f'Scoring {complete}/{total}'
        if cell['fit_review_status'] not in ['passed','pending']: status='Review: '+cell['fit_review_status']
        rows.append(dict(dataset=cell['dataset'],method=cell['method'],training_rows=4000000,
            status=status,fit_status=cell['fit_status'],fit_review_status=cell['fit_review_status'],
            projection_status=cell['projection_status'],score_panels_complete=complete,score_panels_expected=total,
            original_full_union_feasible=cell['original_full_union_feasible']))
    assert len(rows)==26 and sum(r['score_panels_expected'] for r in rows)==150
    total=inventory['benchmark_totals']; text=[
        '# 4M benchmark progress','',f"Observed {inventory['observed_utc']}.",'',
        f"{total['fit_complete']}/26 fits complete, {total['fit_review_passed']}/26 fit reviews passed, "
        f"and {total['complete_public_score_panels']}/150 public score panels complete.",'',
        '| Dataset | Neural 2D | UMAP default 2D | UMAP negative-rate 60 | Neural 3D | UMAP default 3D |',
        '| --- | --- | --- | --- | --- | --- |']
    for dataset in sorted({r['dataset'] for r in rows}):
        lookup={r['method']:r['status'] for r in rows if r['dataset']==dataset}
        text.append('| '+dataset+' | '+' | '.join(lookup.get(m,'—') for m in ['N2','U2-d','U2-n60','N3','U3-d'])+' |')
    text += ['',
        'Each full condition has three reference panels (fixed heldout 1M, training 4M, and training plus projection 12M) for both public independent queries and the declared fitted-query diagnostic. Wikipedia has four panels per method because its original projection role cannot supply the registered 12M union. The missing union is not replaced with a different population.',
        '',
        'Fit completion alone is not a quality result. Independent review and public scoring remain separate. U2-n60 changes negative-sample rate from 5 to 60; all UMAP variants retain 15 nonself source neighbors. The original OpenAlex N2 4M fit is inherited from the accepted corrected common recipe.',
        '',
        'Current metric comparisons: [CSV](metric-comparison-v5-latest.csv). Definitions and scope: [metric card](metric-card.md). Research reference-refitted and frozen-support tile experiments remain separate from this canonical matrix.',
        '',
        f"Active hard reservations total {inventory['active_admission']['effective_hard_memory_gib']} GiB across "
        f"{inventory['active_admission']['threads']} CPU threads, with {inventory['active_admission']['gpu_jobs']} GPU job. "
        f"Completed charged work is {inventory['measured_completed_cost']['charged_cpu_core_hours']:.2f} CPU core-hours and "
        f"{inventory['measured_completed_cost']['gpu_stage_hours']:.2f} GPU stage-hours. These are accounting totals, not a prediction of remaining elapsed time.",
        '']
    document='\n'.join(text); tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    directory=ROOT/'delivery/benchmark-progress-snapshots'; directory.mkdir(parents=True,exist_ok=True)
    path=directory/(tag+'.md'); assert not path.exists(); path.write_text(document)
    stream=io.StringIO(); writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    cp=directory/(tag+'.csv');cp.write_text(stream.getvalue())
    (ROOT/'delivery/benchmark-progress.md').write_text(document)
    (ROOT/'delivery/benchmark-progress.csv').write_text(stream.getvalue())
    output=ROOT/'reports'/('benchmark-progress-'+tag+'.json')
    immutable(output,dict(status='complete',inventory=latest,source=bind(Path(__file__)),
        records=rows,artifacts=[bind(path),bind(cp)],metadata_only=True,protected_roles_opened=False,completed_utc=now()))
    print(json.dumps(dict(report=str(output),document=str(ROOT/'delivery/benchmark-progress.md'),panels=total['complete_public_score_panels'])))


if __name__=='__main__':run()
