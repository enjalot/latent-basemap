"""Unbound report of the exact small-arrival index contract."""
from .common import *
from statistics import median


def timing(cell,count,strategy,k,batch):
    values=[1000*x['seconds'] for x in cell['observations']
        if (x['arrivals'],x['strategy'],x['k'],x['batch'])==(count,strategy,k,batch)]
    return f'{median(values):.3f}' if len(values)==3 else 'Incomplete'


def refresh():
    reg=ROOT/'registrations/hierarchy-window-index-updates-v1.json'
    lines=['# Maintaining a fixed map as points arrive','',
        '[Design](window-index-updates-plan.md) · [Full-population static lookup](full-window-lookup.md) · [Scientific synthesis](window-synthesis.md)','',
        'H38 tests a one-million-point base index plus up to 512 previously placed arrivals. It compares a bounded coordinate buffer with rebuilding the full static index, in both datasets and both 16/64-window native 3D maps. Coordinates remain fixed; own-ID exclusion and stable-ID distance ties are part of this new request contract.','',
        'The first 512 of the existing calibration positions 4096:5120 become arrivals; the last 512 stay disjoint lookup requests. These roles were frozen before outcomes. Arrival coordinates were computed in the earlier map study, so append time excludes embedding, PCA, routing and placement.','']
    if not reg.exists():
        lines+=['**Prepared; not yet admitted.** Waiting for full reservation and storage forecasts after the queued learned-map study is admitted. No numerical result exists yet.','']
        (DOCS/'window-index-updates.md').write_text('\n'.join(lines));return []
    r=read(reg);f=r['forecasts'];events=[]
    lines+=[f'[Frozen registration]({reg}). Full new bounds: **{f["new_cpu_core_hours_bound"]:.3f} CPU-core hours, no GPU time, {f["new_retained_gib_bound"]:.3f} GiB**. [Actual charges](resource-accounting.md).','']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        p=ROOT/'hierarchy'/ds/'window-index-updates-v1/updates.json';lines+=['## '+title,'']
        if not p.exists():lines+=['Pending bounded numerical qualification and measurements.',''];continue
        v=read(p)
        if 'cells' not in v:lines+=[f'Unresolved: {v.get("reason","see receipt")}. [Attempt]({p}).',''];continue
        lines+=[f'Scientific status **{v["scientific_status"]}**. Full worker elapsed {v["elapsed_seconds"]:.2f}s; cumulative peak process RSS {v["process_peak_rss_bytes"]/GIB:.3f} GiB. This process includes both strategies, comparator arrays and dense oracles; its memory is not the size of an isolated serving index.','']
        for c in v['cells']:
            lines += [f'### {c["windows"]} windows','',
                f'Initial buffered-base construction, including sorted ID membership validation: **{c["base_build_seconds"]:.3f}s**. Frozen original coordinates and role hashes match H28. All source coordinate/ID/owner arrays remain unchanged.','',
                '| Cumulative arrivals | New rows | Append, ms | Comparison assembly, ms | Full rebuild, ms | Largest owner buffer |',
                '|---|---:|---:|---:|---:|---:|']
            for s in c['snapshots']:
                lines.append(f'| {s["arrivals"]} | {s["appended"]} | {1000*s["buffer_append_seconds"]:.3f} | {1000*s["comparison_array_assembly_seconds"]:.3f} | {1000*s["full_rebuild_seconds"]:.3f} | {s["maximum_buffer_rows_per_owner"]} |')
            lines+=['','The zero-arrival append records an empty branch, not an update. Full rebuild excludes separately measured comparison-array assembly. Ordered update sizes differ; this is not an isolated marginal cost model.','',
                '| Arrivals | Budget | Buffered 1 query, ms | Rebuilt 1 query | Buffered 512 queries, ms | Rebuilt 512 queries |',
                '|---|---:|---:|---:|---:|---:|']
            for s in c['snapshots']:
                for k in (15,250,2000):
                    lines.append(f'| {s["arrivals"]} | {k} | '+' | '.join(timing(c,s['arrivals'],strategy,k,batch) for batch in (1,512) for strategy in ('buffered','rebuilt'))+' |')
            lines+=['','Numbers are medians of exactly three ordered observations, with incomplete schedules marked explicitly. All batches, ordered timings, candidate counts, returned-arrival counts and output hashes are retained in the source report.','']
        lines += [f'[Raw update costs, observations, all-owner dense checks and immutable coordinates]({p}). Missing or cost-limited snapshots: {len(v["unavailable"])}.','']
        facts=[]
        for c in v['cells']:
            final=[s for s in c['snapshots'] if s['arrivals']==512]
            if final:
                s=final[0]
                facts.append(f'{c["windows"]} windows: final256-row append {1000*s["buffer_append_seconds"]:.3f}ms, full rebuild {1000*s["full_rebuild_seconds"]:.3f}ms; B15/512 buffered {timing(c,512,"buffered",15,512)}ms versus rebuilt {timing(c,512,"rebuilt",15,512)}ms')
        events.append((str(p),f'### {title} — exact index updates in a fixed map\n\n**What did we test?** A bounded arrival buffer versus full rebuilding at1M base rows,16/64windows. **What changed?** Cumulative arrivals0/1/32/256/512 and own-ID exclusion; all existing map coordinates remain fixed. **What did we learn?** {"; ".join(facts) or "No complete final snapshot; inspect bounded attempts."}. **How certain?** Exact original identity hashes, synthetic tie/arrival-order qualification, all-owner dense numerical checks and paired strategy output equality; three ordered shared-host timings do not establish production tails. **What remains unanswered?** Full-corpus updates, sustained streams, concurrency, persistence and a consolidation threshold. **Distinguishing observation:** A preregistered longer arrival stream with complete insertion and consolidation costs would show when buffer query overhead outweighs rebuilding. [Evidence]({p}).\n'))
    lines += ['**Validity:** numerical and identity checks precede timing. **Mechanism:** buffering separates cheap coordinate additions from rebuilding a large static index, at a potential per-query cost. **Utility:** the measured small-arrival request contract only. **Promotion:** not assessed.','',
        'This experiment adds no source-neighbor quality result. Exact coordinate search does not resolve crowding or seams. It excludes large buffers, deletion/replacement, concurrent mutation, durable restart, full-corpus index updates, encoding, placement, rendering and network costs. No threshold or population extrapolation is inferred.','']
    (DOCS/'window-index-updates.md').write_text('\n'.join(lines));return events
