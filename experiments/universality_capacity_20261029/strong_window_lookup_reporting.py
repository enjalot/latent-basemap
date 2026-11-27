"""Unbound H28 reporting; timings do not change scientific gates."""
from .common import *
import statistics


def median_ms(cell, k, batch):
    values = [1000*x['seconds'] for x in cell['observations'] if x['k'] == k and x['batch'] == batch]
    return f'{statistics.median(values):.3f}' if len(values) == 3 else 'Incomplete'


def refresh():
    reg = ROOT/'registrations/hierarchy-strong-window-lookup-v1.json'
    if not reg.exists():
        return []
    r = read(reg)
    f = r['forecasts']
    events = []
    lines = ['# Coordinate lookup in the stronger window maps', '',
        f'[Design](strong-window-lookup-plan.md) · [Registration]({reg}) · [Whole-point insertion](finer-support.md) · [Accounting](resource-accounting.md)', '',
        'H28 measures the cost of finding neighbors in already assigned chart coordinates. Existing 262k-support native 3D maps and their coordinates stay fixed. Both datasets compare 16 and 64 windows at one million clean references, with a separate four-million cell for 64 windows.', '',
        'The index uses exact map-space distance and stable-ID ties. It performs no source-space retrieval or reranking. Calibration queries are absent from the reference pool; clicked-reference self-exclusion is outside this contract. Synthetic numerical fixtures and exhaustive eligible-window oracles for every represented owner precede timing.', '',
        f"Full new bounds: {f['new_cpu_core_hours_bound']:.3f} CPU-core hours, zero GPU-stage hours and {f['new_retained_gib_bound']:.3f} GiB. The planned cache retirement waits for these consumers to close.", '']
    for ds, title in [('openalex', 'OpenAlex'), ('monet', 'MONET')]:
        p = ROOT/'hierarchy'/ds/'strong-window-lookup-v1/lookup.json'
        lines += ['## '+title, '']
        if not p.exists():
            lines += ['Pending bounded CPU measurement.', '']
            continue
        v = read(p)
        lines += ['| Windows / references | Index build, s | 1 query, B15, ms | 1 query, B2000, ms | 1024 queries, B15, ms | 1024 queries, B2000, ms |',
            '|---|---:|---:|---:|---:|---:|']
        for c in v['cells']:
            lines.append(f"| {c['windows']} / {c['references']/1e6:g}M | {c['index_build_seconds']:.3f} | {median_ms(c,15,1)} | {median_ms(c,2000,1)} | {median_ms(c,15,1024)} | {median_ms(c,2000,1024)} |")
        lines += ['', f"Scientific status **{v['scientific_status']}**. [All raw ordered observations, load costs, complete dense-oracle checks and memory accounting]({p}).", '']
        if 'elapsed_seconds' in v:
            lines += [f"Worker elapsed {v['elapsed_seconds']:.2f}s; cumulative process peak RSS {v['process_peak_rss_bytes']/GIB:.3f} GiB. Identity verification took {v['input_identity_verification_seconds']:.3f}s. These are separate from the warm timings above.", '']
            for load in v['load_records']:
                lines += [f"{load['geometry']} archive/decompression: {load['archive_read_decompress_coordinate_seconds']:.3f}s, shared across that geometry’s population cells; compressed input {load['compressed_bytes']/2**20:.2f} MiB.", '']
        if v['unavailable']:
            lines += ['Unresolved work: '+str(v['unavailable']), '']
        finding = '; '.join(f"{c['windows']} windows/{c['references']/1e6:g}M: index {c['index_build_seconds']:.3f}s, B15 singleton {median_ms(c,15,1)}ms, B2000 batch1024 {median_ms(c,2000,1024)}ms" for c in v['cells'])
        events.append((str(p), f"### {title} — stronger-map coordinate lookup\n\n**What did we test?** Exact static coordinate indexing after point placement. **What changed?** Existing16/64window maps at1M and64windows at4M; no coordinates or source quality targets changed. **What did we learn?** {finding}. **How certain?** Qualified distance/tie handling, exhaustive all-represented-owner checks and three ordered observations on this host; no latency-tail or causal speedup claim. **What remains unanswered?** Full-population index memory/lookup, incremental index updates, clicked-point self-exclusion and complete product latency. **Distinguishing observation:** A separately budgeted full-population index with the same request contract would test whether the4M costs extrapolate; H24 already measures the distinct new-point placement path. [Evidence]({p}).\n"))
    lines += ['The table reports medians of three ordered observations, not latency percentiles or independent scientific replications. The linked records retain batches 32 and 256 and budget 250 as well. Index build, archive loading, identity hashing, cumulative RSS and explicit array sizes have different scopes.', '',
        'Validity: qualified exact coordinate ordering and unchanged inputs. Mechanism: indexing an existing geometry has a separate cost from placing an arrival. Utility: a measured prototype cost profile at the stated populations. Promotion: not assessed. The 4M cell has no matched strong16-window comparison because that cache was already retired. No full69.7M timing or memory extrapolation is asserted.', '',
        'Source encoding, PCA, overview lookup, chart placement, rendering, network delivery and index updates are outside these lookup timings. [H24](finer-support.md) retains the separate whole-point insertion measurements.', '']
    (DOCS/'strong-window-lookup.md').write_text('\n'.join(lines))
    return events
