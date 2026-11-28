"""Separate input identity, numerical sensitivity and hidden-state collapse."""
from .common import *
import csv


def refresh():
    reports=[(p,read(p)) for p in sorted((ROOT/'reports').glob('coordinate-collision-diagnostic-*-v1.json')) if read(p).get('status')=='complete']
    sp=ROOT/'collision-report-state.json';previous=read(sp) if sp.exists() else {};new=[(p,r) for p,r in reports if str(p) not in previous.get('seen',[])]
    lines=['# Why do distinct reference records share exact coordinates?','',f'Updated {now()}. [Campaign](README.md) · [Width contrasts](comparison-report.md) · [Quality and cost](quality-cost-report.md)','',
        f'**{len(reports)}/2 registered diagnostics complete.** MONET’s large-width Wshort profile exposed more exact FP32 collisions than its medium-width counterpart. The diagnostic roster then froze both spaces before the OpenAlex large endpoint. This is an exploratory explanation of a selected failure pattern, not confirmation or a new fit.','',
        'For each large map, every clean1M reference coordinate is counted. The fixed selection takes at most512 stable-ID-ordered members of the largest exact group,64 members of other collision groups and128 records with unique coordinates. The matched medium and large Wshort checkpoints then evaluate those same canonical FP32 inputs on CPU in FP32 and FP64. FP64 upcasting preserves every stored input and weight value exactly. Official GPUFP32 scores remain unchanged.','',
        '| Space | All colliding rows /1M | Largest group / selected members | Unique canonical inputs / source families among selected largest group | Median / maximum source cosine distance within selected largest group |','|---|---|---|---|---|']
    for p,r in reports:
        c=r['census'];g=r['source_groups']['largest_collision'];d=r['largest_group_source_pair_cosine'];spread='not applicable' if d is None else f"{d['quantiles'][2]:.6g} / {d['quantiles'][-1]:.6g}"
        lines.append(f"| {r['dataset']} | {c['collision_rows']:,} | {c['largest_exact_collision']:,} / {c['largest_members_selected']} | {g['unique_input_rows']} / {g['distinct_families']} | {spread} |")
    if not reports:lines+=['| Waiting for registered endpoint diagnostics | — | — | — | — |']
    lines+=['','Collision rows count every member of a repeated coordinate group, including its first member. Exact canonical input equality concerns the qualified embedding representation; it is not a raw-image or document-duplication claim. Pairwise source distances describe only the selected largest group.','',
        '| Space | Width | Selected largest-group rows | Unique CPUFP32 outputs | Unique CPUFP64 outputs | Maximum absolute FP32–FP64 coordinate difference |','|---|---:|---:|---:|---:|']
    for p,r in reports:
        for w,v in r['models'].items():
            g=v['groups']['largest_collision'];difference=g['max_abs_cpu_fp32_minus_fp64'];d='not applicable' if difference is None else f'{difference:.6g}'
            lines.append(f"| {r['dataset']} | {w} | {g['records']} | {g['unique_cpu_fp32_coordinates']} | {g['unique_cpu_fp64_coordinates']} | {d} |")
    lines+=['','| Space | Selected rows | Stored GPUFP32 versus CPUFP32: exact rows / maximum absolute difference | GPUFP32 versus CPUFP64 maximum difference |','|---|---:|---|---:|']
    for p,r in reports:
        v=r['precision'];lines.append(f"| {r['dataset']} | {v['selected_records']} | {v['gpu_fp32_vs_cpu_fp32_exact_rows']} / {v['gpu_fp32_vs_cpu_fp32_max_abs']:.6g} | {v['gpu_fp32_vs_cpu_fp64_max_abs']:.6g} |")
    lines+=['','Backend differences are reported directly. They do not silently replace the registered projection arithmetic or establish a precision repair for the full catalog.','',
        '## Where does variation disappear?','',
        'Each leaf-module boundary records centered RMS across the selected largest group, exact constant-feature counts and features that are zero for every selected record. Linear-layer inputs also expose the intervening functional ReLU or residual sum. A constant residual-branch output alone does not imply a constant residual state; read the next module’s input as well.','',
        '| Space / width / arithmetic | Layer | Input centered RMS | Output centered RMS | Output constant / all-zero / total features |','|---|---|---:|---:|---|']
    rows=[]
    for p,r in reports:
        for w,v in r['models'].items():
            for precision in ['fp32','fp64']:
                for t in v['layer_trace_cpu_'+precision]:
                    a,b=t['input'],t['output'];lines.append(f"| {r['dataset']} / {w} / {precision} | {t['layer']} | {a['rms_centered_vector']:.6g} | {b['rms_centered_vector']:.6g} | {b['constant_features']} / {b['all_zero_features']} / {b['features']} |")
                    rows.append(dict(dataset=r['dataset'],width=w,precision=precision,layer=t['layer'],module_type=t['type'],input_rms=a['rms_centered_vector'],output_rms=b['rms_centered_vector'],input_constant_features=a['constant_features'],output_constant_features=b['constant_features'],output_all_zero_features=b['all_zero_features'],output_features=b['features'],output_max_feature_range=b['largest_feature_range']))
    cp=DOCS/'collision-layer-traces.csv'
    if rows:
        with cp.open('w',newline='') as out:w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        lines+=['','[All layer traces](collision-layer-traces.csv). The source artifacts retain all selected subgroups, predictions, identities, values and exact model bindings.']
    lines+=['','## Existing queries at the largest coordinate','',
        '| Space / query role | Coincident / total queries | Descriptive B15 / B250 / B2000 recovery (%) |','|---|---|---|']
    for p,r in reports:
        for name,v in r['query_coincidences'].items():
            quality='not applicable' if v['mean_recall'] is None else ' / '.join(f'{100*x:.3f}' for x in v['mean_recall'][:3])
            lines.append(f"| {r['dataset']} / {name} | {v['coincident_queries']} / {v['total_queries']} | {quality} |")
    lines+=['','These are selected, often tiny groups; no uncertainty interval, population failure-rate estimate or selected-subgroup significance claim is made. Their official profiles already integrate complete source/map distance ties fractionally.','',
        'Validity: stable selection, duplicate-input, precision-only collision and dead-ReLU fixtures pass before execution. Actual source/model hashes, whole coordinate counts, finite predictions and exact castback of upcast weights are checked. Mechanism: splitting under higher precision supports arithmetic sensitivity; persistence with distinct inputs and zero-variation activations supports checkpoint-specific collapse in the selected region. FP64 is not a proof about exact real arithmetic.','',
        'Utility: this diagnosis identifies a failure mode without changing official quality or making a serving fix. It does not identify whether training history, activation choice or representation geometry caused the learned failure. A prospectively registered activation/optimization intervention would distinguish those causes. **Promotion is not assessed.**','',
        'The two jobs reserve at most1.7 CPU-core hours including controllers,8GiB per job and0.04GiB output, with no new GPU time or fits. Actual usage and failed attempts enter the unchanged campaign ledger.','']
    for p,r in reports:lines.append(f'- [{p.stem}]({p}) (gsv): exact inputs, complete traces, selected predictions, controls and measured wall time.')
    temporal=[(p,read(p)) for p in sorted((ROOT/'reports').glob('collision-timecourse-*-v1.json')) if read(p).get('status')=='complete']
    lines+=['','## Was the later collision group already collapsed earlier?','',
        f'**{len(temporal)}/2 registered earlier-checkpoint diagnostics complete.** The fixed selected records from the later323102-update diagnostic are evaluated at161551 updates, using the identical canonical inputs and unchanged stored weights in CPUFP32/FP64. This selection is conditioned on later behavior; it cannot estimate earlier population collision incidence. Snapshot differences can locate change to an interval, without identifying its cause.','',
        '| Space / width | Selected later-largest-group rows | Earlier unique CPUFP32 / CPUFP64 coordinates | Earlier / later CPUFP64 centered output RMS | Earlier final-up ReLU: zero / total features |', '|---|---:|---|---|---|']
    for p,r in temporal:
        for width,v in r['models'].items():
            g=v['groups']['largest_collision'];a=g['early_fp64_spread'];b=g['late_fp64_spread'];trace=next((t for t in v['layer_trace_cpu_fp64'] if t['layer']=='up.1'),None)
            spread='not applicable' if a is None else f"{a['rms_centered_vector']:.6g} / {b['rms_centered_vector']:.6g}"
            zero='not applicable' if trace is None else f"{trace['output']['all_zero_features']} / {trace['output']['features']}"
            lines.append(f"| {r['dataset']} / {width} | {g['records']} | {g['unique_cpu_fp32_coordinates']} / {g['unique_cpu_fp64_coordinates']} | {spread} | {zero} |")
        lines+=['',f'[{p.stem}]({p}) (gsv) retains every subgroup, complete traces, both precision outputs, unaligned movement and exact identities. Movement is descriptive and includes global layout changes.']
    if not temporal:lines.append('| Waiting for selected-region diagnostics | — | — | — | — |')
    lines+=['','The temporal continuation reserves at most1.7 additional CPU-core hours, zero GPU time and0.04GiB output. A prospective activation or optimizer intervention remains necessary to test a training cause or useful repair; it is not executed by this diagnostic.']
    (DOCS/'collision-diagnostic-report.md').write_text('\n'.join(lines)+'\n')
    with (DOCS/'report.md').open('a') as out:out.write('\n[Coordinate-collision diagnosis](collision-diagnostic-report.md) compares unchanged weights in CPUFP32/FP64 and locates loss of variation without changing official scores.\n')
    if new:
        with (DOCS/'journal.md').open('a') as out:
            out.write('\n## '+now()+' — Bounded coordinate-collision diagnosis\n\n**What did we test?** Input equality, unchanged-weight precision and layer variation in a fixed selected collision group. **What changed and what did we learn?**\n\n')
            for p,r in new:
                c=r['census'];g=r['source_groups']['largest_collision'];v=r['models']['4096']['groups']['largest_collision']
                out.write(f"- {r['dataset']}: largest saved group{c['largest_exact_collision']}; selected{g['records']} rows have{g['unique_input_rows']} unique canonical inputs. The unchanged large model yields{v['unique_cpu_fp32_coordinates']} CPUFP32 and{v['unique_cpu_fp64_coordinates']} CPUFP64 coordinates. Detailed traces and controls are in the linked report.\n")
            out.write('\n**How certain?** Exact finite-array/selected-checkpoint observations, without a population or fit-variance interval. **Unanswered:** Why training produced this behavior and whether an intervention fixes it without harming other queries. **Distinguishing observation:** A separately registered activation or optimizer comparison, with full retrieval/tail/coverage profiles. Official arithmetic and scores are unchanged.\n')
    manifest=read(DOCS/'evidence/manifest.json');manifest['coordinate_collision_diagnostics']=[bind(p) for p,r in reports];manifest['collision_timecourse']=[bind(p) for p,r in temporal]
    if rows:manifest['collision_layer_traces']=bind(cp)
    write(DOCS/'evidence/manifest.json',manifest);write(sp,dict(updated_utc=now(),seen=[str(p) for p,r in reports]))


if __name__=='__main__':refresh()
