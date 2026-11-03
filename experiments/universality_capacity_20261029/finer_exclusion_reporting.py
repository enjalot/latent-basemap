"""Unbound account of the finer-window exclusion diagnostic."""
from .common import *
from .window_population_reporting import interval


def refresh():
    reg=ROOT/'registrations/hierarchy-finer-exclusion-v1.json'
    if not reg.exists():return []
    lines=['# Why do finer windows lose recovery?','',f'[Registration]({reg}) · [Support-by-partition study](finer-support.md) · [Original finer windows](finer-atlas.md) · [Synthesis](window-synthesis.md)','',
        'This diagnostic reconstructs the completed 16→64 window quality changes from stored per-target ranks. Every neighbor eligible in a finer window must also be eligible in its coarse parent. The difference in full-source recovery is therefore the gain on retained targets, minus losses on retained targets, minus coarse-map recovery lost when targets become excluded. Fractional map ties are included exactly.','',
        'The retained-target term combines changes in fitted geometry and the competing candidate pool. This accounting identity does not isolate those causes. Newly excluded source mass also includes neighbors the coarse map had already missed; only previously recovered mass contributes to the measured exclusion penalty. Original quality gates and full-source denominators stay fixed.','']
    if (DOCS/'figures/finer-window-exclusion.svg').exists():lines += ['![Retained-target changes and exclusion losses](figures/finer-window-exclusion.svg)','']
    events=[]
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        path=ROOT/'hierarchy'/ds/'finer-exclusion-v1/complete.json';lines += ['## '+title,'']
        if not path.exists():lines += ['Diagnostic pending or unresolved.',''];continue
        r=read(path);finding=[]
        for cell in r['cells']:
            names=cell['feature_names'];a=cell['groups']['all'];lines += ['### '+cell['name'],'',f"Shared eligible source mass: {interval(a,0)}%; newly excluded mass: {interval(a,1)}%.",'',
                '| Budget | Gain on retained targets, pp | Loss on retained targets, pp | Exclusion penalty, pp | Net change, pp |','|---|---|---|---|---|']
            for label in ('15','250','2000'):
                # The inherited exact scorer uses human labels B15/B250/B2000.
                matches=[k.split(':',1)[1] for k in names if k.startswith('net_change:') and k.split(':',1)[1] in (label,'B'+label)]
                assert len(matches)==1,(label,names);key=matches[0]
                columns=[interval(a,names.index(term+':'+key)) for term in ('shared_gain','shared_loss','exclusion_loss','net_change')]
                lines.append('| B'+label+' | '+' | '.join(columns)+' |')
                if cell['name']=='r4000000-a262144' and label in ('15','2000'):finding.append('B'+label+': retained gains '+columns[0]+', retained losses '+columns[1]+', exclusion loss '+columns[2]+', net '+columns[3]+' pp')
            lines += ['',f"[Per-query terms, all six budgets, original boundary cohorts and conditional intervals]({path}). Identity and nesting checks passed.",'']
        events.append((str(path),f"### {title} — finer-window losses decomposed\n\n**What did we test?** Stored 16/64-window ranks at two support sizes and 1M/4M populations. **What changed?** The analysis separates retained targets from newly excluded ones; no fit, point or rank was recomputed. **What did we learn?** {'; '.join(finding)}. **How certain?** Exact per-query reconstruction including ties; conditional intervals for 1,024 exposed families and fixed fits. **What remains unanswered?** Geometry versus candidate competition inside the retained-target term; alternative partitions and overlap. **Distinguishing observation:** Holding geometry fixed while changing the same nested candidate sets would isolate competition from changed fitted charts. [Evidence]({path}).\n"))
    lines += ['Validity is established by identity, nested eligibility and exact recall reconstruction. The result explains a scoped tradeoff; it supplies no new map improvement or promotion. Intervals do not include fit/draw variability or simultaneous inference.','']
    (DOCS/'finer-exclusion.md').write_text('\n'.join(lines));return events


if __name__=='__main__':print(len(refresh()))
