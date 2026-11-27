"""Unbound H36 serving report; fixed-map quality and insertion costs stay separate."""
from .common import *
from .strong_window_lookup_reporting import median_ms


def refresh():
    reg = ROOT/'registrations/hierarchy-full-window-lookup-v1.json'
    if not reg.exists():
        return []
    events = []; f = read(reg)['forecasts']
    lines = ['# Static coordinate lookup at the full population', '',
        f'[Design](full-window-lookup-plan.md) · [Registration]({reg}) · [Four-million timings](strong-window-lookup.md) · [Full-population quality](finer-full-population.md)', '',
        'H36 measures exact coordinate lookup in the existing 64-window native 3D maps at all 6,275,644 clean OpenAlex and 69,722,800 clean MONET references. The same 1,024 calibration queries remain disjoint from references. Lookup follows a fixed assigned window and uses explicit float64 distances with stable-ID ties. It creates no new layout and performs no source-space reranking.', '',
        'The original full coordinates were retained only as hashes. Each dataset therefore needs a newly charged reconstruction of the exact frozen map. Complete coordinate, owner, source-stream and reference-ID hashes must equal H27 before any index measurement. Additional retained-prefix and query checks must also match. This is a dependency reconstruction, not another scientific fit or query draw.', '',
        f"Registered full bounds: **{f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours, {f['new_cpu_core_hours_bound']:.3f} CPU-core hours and {f['new_retained_gib_bound']:.3f} GiB**. The whole stage, including CPU index work, is charged because full coordinates remain in ordinary RAM. [Actual charges](resource-accounting.md).", '']
    figure=DOCS/'figures/full-window-index-cost-v1.svg'
    if figure.exists():
        lines += ['![Static index construction and measured lookup through the full populations](figures/full-window-index-cost-v1.svg)', '',
            '[Figure source values and exact inputs](figures/full-window-index-cost-v1.sources.json). Error bars show the observed range of three ordered timings, not confidence intervals.', '']
    for ds, title in [('openalex', 'OpenAlex'), ('monet', 'MONET')]:
        out = ROOT/'hierarchy'/ds/'full-window-lookup-v1'; p = out/'lookup.json'
        lines += ['## '+title, '']
        if not p.exists():
            lines += ['Pending bounded reconstruction and serving measurement.', '']
            continue
        v = read(p)
        if 'observations' not in v:
            lines += [f'Unresolved: {v.get("reason", "see bounded attempt")}. [Receipt]({p}).', '']
            continue
        lines += [f"Scientific status: **{v['scientific_status']}**, {v['references']:,} references. Index construction: **{v['index_build_seconds']:.3f} seconds**.", '',
            '| Output budget | 1 query, ms | 32 queries, ms | 256 queries, ms | 1,024 queries, ms |', '|---|---:|---:|---:|---:|']
        for k in (15, 250, 2000):
            lines.append(f'| {k:,} | '+' | '.join(median_ms(v,k,n) for n in (1,32,256,1024))+' |')
        reconstruction = read(checked(v['reconstruction']))
        lines += ['', f"New dependency reconstruction: {reconstruction['source_read_seconds']:.2f}s source/PCA reading and {reconstruction['kernel_seconds']:.2f}s mapping kernel; total reconstruction elapsed {reconstruction['elapsed_seconds']:.2f}s. Dense index qualification took {v['oracle_seconds']:.2f}s. The whole worker elapsed {v['elapsed_seconds']:.2f}s. These costs are separate from warm lookup.", '',
            f"Current process RSS before/after index: **{v['process_rss_before_index_bytes']/GIB:.3f} → {v['process_rss_after_index_bytes']/GIB:.3f} GiB**. Cumulative process peak, including reconstruction: **{v['process_peak_rss_bytes']/GIB:.3f} GiB**. The difference is not isolated index allocation.", '',
            '| Explicit payload | GiB |', '|---|---:|']
        for name, size in v['explicit_payload_bytes'].items():
            lines.append(f'| {name} | {size/GIB:.4f} |')
        lines += ['', 'Payloads include intentional index copies, may alias other inputs and omit tree nodes, Python objects and allocator overhead. They must not be summed and called total process memory.', '',
            f'[All ordered observations, candidate counts, output hashes, memory and 64-owner dense oracles]({p}) · [Exact reconstruction]({v["reconstruction"]["path"]}) · [Unchanged source-quality profile]({v["original_quality"]["path"]})', '']
        events.append((str(p), f'### {title} — full-population coordinate indexing\n\n**What did we test?** Exact static coordinate lookup at {v["references"]:,} clean references in the existing 64-window 3D map. **What changed?** Population size for the serving measurement; the full evaluated geometry was reconstructed and verified exactly. **What did we learn?** Index build {v["index_build_seconds"]:.3f}s; warm B15 singleton {median_ms(v,15,1)}ms; B2000 batch1024 {median_ms(v,2000,1024)}ms. **How certain?** Complete original hashes, all-owner dense oracles and three ordered shared-host timing observations. **What remains unanswered?** Incremental updates, clicked-reference self-exclusion, production latency tails and the complete application path. **Distinguishing observation:** An explicit update and request contract tested on this fixed geometry would establish whether these static costs survive the intended interaction pattern. [Evidence]({p}).\n'))
    lines += ['**Validity:** exact reconstruction and exhaustive eligible-window numerical oracles are required before timing. **Mechanism:** index lookup has a different scaling cost from source-space placement. **Utility:** measured prototype cost for this static contract. **Promotion:** not assessed.', '',
        'Three ordered observations yield medians, not latency confidence intervals or production tails. Encoding, new-point insertion, rendering, network delivery, clicked-reference exclusion and incremental updates are outside these warm timings. The full quality, tails, coverage, density and movement profile remains the linked H27 evidence; lookup speed does not repair weak source-neighbor recovery.', '']
    (DOCS/'full-window-lookup.md').write_text('\n'.join(lines))
    return events
