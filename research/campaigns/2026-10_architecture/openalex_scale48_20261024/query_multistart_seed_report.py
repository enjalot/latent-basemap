"""Display the complete local-seed roster without selecting a winning seed."""
from .common import *
from . import query_multistart_seed_replications as experiment
from . import query_multistart as original
import csv


def run():
    r=read(experiment.MASTER);cases=[];metrics=[];inputs=[bind(experiment.MASTER)]
    roster=[dict(seed=42,name=r['control_name'],key=None),*r['cases']]
    labels=['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%']
    for row in roster:
        gate=original.paths(4000000)[3] if row['seed']==42 else experiment.case_paths(row['key'])[3]
        record=dict(seed=row['seed'],name=row['name'],status='pending',gate=str(gate))
        if gate.exists():
            g=read(gate);assert g['status']=='complete';inputs.append(bind(gate))
            if row['seed']!=42:assert g['composition_registration']==bind(experiment.MASTER)
            comparison=read(g['comparison']['path']);assert bind(g['comparison']['path'])==g['comparison']
            control=read(comparison['control']['path']);assert bind(comparison['control']['path'])==comparison['control']
            record.update(status='complete',primary=g['primary_global'],
                gate_passed=g['four_million_replication_gate'] if row['seed']==42 else g['composition_gate_passed'])
            for result in comparison['records']:
                for j,label in enumerate(labels):
                    metrics.append(dict(seed=row['seed'],method=result['name'],metric=label,
                        value=result['means'][j],baseline=control['global_recall'][j],
                        difference=result['differences'][j],ci_low=result['ci95'][j][0],
                        ci_high=result['ci95'][j][1],evidence=result['score']['path']))
        cases.append(record)
    table=ROOT/'delivery/query-multistart-local-seeds.csv'
    with table.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['seed','method','metric','value','baseline','difference','ci_low','ci_high','evidence'])
        w.writeheader();w.writerows(metrics)
    completed=sum(row['status']=='complete' for row in cases)
    lines=['# Local-seed replication of four-start query placement','',
        f'Observed {now()}: {completed}/3 seed comparisons complete, including the existing seed42 control.', '',
        'The registered seed43/44 cold and occupancy fits are reused. Their original canonical-neural completion prerequisite is retained; all26 canonical fits are now reviewed. '
        'This extension adds no fit and changes no numerical placement rule or gate. All seeds are retained.', '',
        'Each map fits the same 4M projection references inside the same 512 owners, obtained by subdividing 256 coarse owners. '
        'Actual coarse source support remains 2M. The local t-SNE initialization and occupancy sampling seeds change together; '
        'the coarse neural model, owner partition and dataset do not change. These are not replications of the separate direct512 actual-4M-support maps.', '',
        '| Local seed | '+' | '.join(labels)+' | Original within-map gate |',
        '|---|'+''.join('---:|' for _ in labels)+'---|']
    for row in cases:
        vals=[f'{v*100:.4f}%' for v in row['primary']['means']] if row['status']=='complete' else ['Pending']*6
        gate=('Pass' if row['gate_passed'] else 'Fail') if row['status']=='complete' else 'Pending'
        lines.append('| '+str(row['seed'])+' | '+' | '.join(vals)+' | '+gate+' |')
    lines+=['', 'Both two-start and four-start results are compared against each map\'s own two-sweep line placement. '
        'Four starts is the frozen primary. Seed43/44 are also compared with seed42 using paired public-query family intervals. '
        'Three-seed means, standard deviations and ranges will be descriptive; a query bootstrap does not measure optimizer-seed uncertainty.', '',
        'Reference density, shape and diffuse-mass measures reuse each seed\'s unchanged map. New query coordinates receive separate '
        'retrieval, source-excess and tile diagnostics. The original loading and coverage constraints remain fixed. '
        'The experiment introduces no automatic 8M transfer and no best-seed selection.', '',
        '[All six budgets and paired differences](query-multistart-local-seeds.csv) · '
        '[Actual-support compositions](round19-query-multistart-compositions.md)', '']
    summary=experiment.BASE/'summary.json'
    if summary.exists():
        s=read(summary);assert s['registration']==bind(experiment.MASTER);inputs.append(bind(summary))
        lines+=['| Method | B15 mean across three seeds | Sample SD | Minimum–maximum |', '|---|---:|---:|---:|']
        for d in s['descriptive_local_seed_dispersion']:
            lines.append(f"| {d['method']} | {100*d['mean'][0]:.4f}% | {100*d['standard_deviation'][0]:.4f} pp | "
                f"{100*d['minimum'][0]:.4f}%–{100*d['maximum'][0]:.4f}% |")
        lines.append('')
    doc=ROOT/'delivery/query-multistart-local-seeds.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/query-multistart-local-seed-delivery-latest.json',dict(
        status='complete' if completed==3 else 'partial',completed_seeds=completed,expected_seeds=3,
        cases=cases,inputs=inputs,document=bind(doc),csv=bind(table),source=bind(Path(__file__)),observed_utc=now()))
    print(f'Local-seed query report: {completed}/3 complete; all seeds retained.',flush=True)


if __name__=='__main__':run()
