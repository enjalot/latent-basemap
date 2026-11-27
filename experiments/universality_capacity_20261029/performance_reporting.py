"""Living complete-insertion report; numerical evidence is immutable."""
from .common import *


def refresh():
    registration = ROOT/'registrations/hierarchy-insertion-performance-v1.json'
    if not registration.exists():
        return []
    lines = ['# New-point insertion: complete pipeline cost', '',
             f'[Frozen registration]({registration}) · [Atlas quality](hierarchy-atlas-report.md) · [Seams](seam-report.md)', '',
             'The same frozen65,536-support atlas produces an overview and a named local-chart coordinate for each new point. This audit times source preparation, routing, exact anchor lookup, transfers and interpolation. It does not change the map or fit on arrivals.', '',
             'Calibration roles are fixed before timing. Three repeated timings measure runtime variability, not scientific replication. The first request uses a fresh application worker; the operating-system page cache is uncontrolled. Encoder inference, map-neighbor retrieval, network transport and rendering are outside the measured path.', '']
    events = []
    for ds in ('openalex', 'monet'):
        p = ROOT/'hierarchy'/ds/'atlas-v1/insertion-performance-v1.json'
        lines += ['## '+ds, '']
        if not p.exists():
            lines += ['Awaiting the valid atlas projection and bounded GPU timing stage. No performance conclusion yet.', '']
            continue
        value = read(p)
        if value.get('status') != 'complete':
            continue
        cold = value['cold']['module_entry_to_ready_first_point_seconds']
        state = value['state']
        lines += [f'First application request, including startup and support loading: **{cold:.3f} seconds**. Full FP32 support alone occupies **{state["support_fp32_bytes"]/1024**2:.1f} MiB**. [Raw timings, identities and state accounting]({p}).', '',
                  '| Arrival batch | Complete request, median [min, max] ms | Source/PCA ms | Both anchor searches ms | Routing + interpolation ms |',
                  '|---|---|---|---|---|']
        for observation in value['warm']:
            s = observation['summary']
            total = s['complete_request_seconds']
            source = s['source_fetch_pca_normalization_seconds']['median']
            searches = sum(s[k]['median'] for k in ['root_anchor_search_and_transfer_seconds', 'local_anchor_search_and_transfer_seconds'])
            geometry = sum(s[k]['median'] for k in ['routing_seconds', 'root_coordinate_seconds', 'local_coordinate_seconds'])
            lines.append(f'| {observation["rows"]:,} | {1000*total["median"]:.2f} [{1000*total["minimum"]:.2f}, {1000*total["maximum"]:.2f}] | {1000*source:.2f} | {1000*searches:.2f} | {1000*geometry:.2f} |')
        lines += ['', 'Component medians need not add to the median total. All original H1 calibration coordinates, reordered/mixed/singleton requests, reloaded chart states and old support coordinates are byte-identical. This establishes persistence for the tested frozen rule; it does not establish useful geometry or interactive latency at larger support.', '',
                  'Validity: numerical and identity checks passed. Mechanism: stage costs of the existing exhaustive implementation. Utility: measured complete placement cost in this shared-host run. Promotion: not assessed.', '']
        singleton = value['warm'][0]['summary']['complete_request_seconds']['median']
        batch = value['warm'][-1]['summary']['complete_request_seconds']['median']
        events.append((str(p), f'### {ds} — complete frozen-window insertion\n\n**What did we test?** The unchanged atlas serving pipeline on1/32/256/1024 calibration arrivals. **What changed?** Arrival count and application startup state only. **What did we learn?** First application point took{cold:.3f}s; warm singleton median{singleton*1000:.2f}ms;1024-point median{batch:.3f}s. All coordinate-persistence checks passed. **How certain?** Three timing observations per size on shared hardware, no latency-tail or cross-fit claim. **Unanswered:** Faster exact lookup, larger support and arrival optimization quality. **Distinguishing observation:** A separately registered lookup implementation that preserves coordinates while lowering the dominant measured stage, or an arrival-control contrast if insertion quality is limiting. [Complete evidence]({p}).\n'))
    lines += ['## Remaining question', '', 'Hard-anchor arrival optimization is not executed by this timing audit. Its quality, arrival-batch dependence and old-coordinate behavior require a separate registered comparison selected using the fitted/unseen atlas evidence.']
    (DOCS/'insertion-performance.md').write_text('\n'.join(lines)+'\n')
    return events
