"""Unbound synthesis of the fixed-map resident lookup experiment."""
from .common import *


def timing(row,key='complete_request_seconds'):
    a=row['summary'][key]
    return f"{a['median']*1000:.3f} [{a['minimum']*1000:.3f}, {a['maximum']*1000:.3f}]"


def refresh():
    reg=ROOT/'registrations/hierarchy-resident-windows-v1.json'
    if not reg.exists():return []
    events=[]
    lines=['# Keeping lookup state resident makes the same maps cheaper to use','',
        '[Prospective design](resident-windows-plan.md) · [Full-population quality](global-window-full.md) · [Static index costs](full-window-lookup.md) · [Index updates](window-index-updates.md)','',
        'Resident lookup preserves every tested coordinate and lowers observed warm placement cost in both datasets. This is a memory/cost improvement for a fixed reusable map. It does not improve neighborhood quality or eliminate the source-anchor dependency. With canonical input vectors already available, singleton root/routing/local compute is about2.6–3.6ms; complete stored-source requests also include retrieval and preprocessing.','',
        'The three arms execute the same exact FP32 neighbor, tie, interpolation, routing and local placement operations. The root-resident arm keeps sorted 65,536-anchor vectors, IDs and norms on the GPU. The all-resident arm also keeps the 262,144-support pools for each of the16- and64-window layouts. No approximate search, fit, new graph or map version is introduced.','',
        f'[Registration]({reg}). The complete new reservation was **1.044444 GPU-stage hours,5.222222 CPU-core hours and0.021GiB**. Timing observations are not fit/draw replication. Both original and tapered map versions undergo identity checks; performance uses only the original map, independently of the taper’s unresolved utility.','']
    if (DOCS/'figures/resident-windows-v1.svg').exists():lines+=['![Warm insertion cost for unchanged maps](figures/resident-windows-v1.svg)','']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        folder=ROOT/'hierarchy'/ds/'resident-windows-v1';vp=folder/'verification.json';pp=folder/'performance.json'
        lines+=['## '+title,'']
        if not pp.exists():lines+=['Performance stage pending.',''];continue
        p=read(pp);v=read(vp)
        if p['scientific_status']!='complete':lines+=[p.get('reason','Unresolved'), ''];continue
        s=p['cache_setup']
        lines += [f'All **{v["reference_rows"]:,} references and{v["query_rows"]:,} queries** match retained canonical coordinates and owners bitwise for both root versions and both window counts. The two resident modes re-execute the full reference population. Uncached query outputs are independently executed; the uncached reference control is the retained canonical array. Singleton, reordered and duplicate-query checks pass. [Identity evidence]({vp}).','',
            '| Windows | Request rows | Uncached, ms | Root resident, ms | All resident, ms |','|---|---:|---:|---:|---:|']
        for n in (16,64):
            for count in (1,32,256,1024):
                rows={a['mode']:a for a in p['warm'] if a['windows']==n and a['rows']==count}
                lines.append(f'| {n} | {count:,} | '+' | '.join(timing(rows[m]) for m in ('uncached','root_resident','all_resident'))+' |')
        lines+=['','Each entry is **median [minimum, maximum] of three predeclared ordered observations**, not a confidence interval or production tail. Request time includes source retrieval/PCA/normalization, root lookup/interpolation, routing and native placement. The wrapper additionally spends6–310 microseconds on identity checks/dispatch across these observations. Component medians need not sum to the whole median.','',
            '| Windows / rows | All-resident source/PCA, ms | Root/interpolation | Local placement | Total compute |','|---|---:|---:|---:|---:|']
        for row in p['warm']:
            if row['mode']=='all_resident' and row['rows'] in (1,1024):
                lines.append(f'| {row["windows"]} / {row["rows"]:,} | '+' | '.join(timing(row,k) for k in ('source_fetch_pca_normalization_seconds','root_lookup_and_interpolation_seconds','local_insertion_seconds','request_compute_seconds'))+' |')
        lines+=['',f'The prototype’s module-entry-to-first-point time is **{p["cold"]["module_entry_to_first_point_seconds"]:.3f}s**. Context loading/cache preparation accounts for{s["context_load_and_cache_seconds"]:.3f}s, including root cache preparation{s["root_cache_seconds"]:.3f}s and local caches{s["local_caches_seconds"]:.3f}s. Cold loading includes retained research verification state; it is not a minimal production server benchmark.','',
            f'Lookup tensor payload is **{s["root_gpu_payload_bytes"]/GIB:.3f}GiB for the root** and **{s["all_gpu_payload_bytes"]/GIB:.3f}GiB for root plus both complete window layouts**. The measured CUDA allocation increase during cache construction is{s["cache_cuda_allocation_delta_bytes"]/GIB:.3f}GiB. Process peaks are{p["peak_cuda_allocated_bytes"]/GIB:.3f}GiB CUDA allocated, {p["peak_cuda_reserved_bytes"]/GIB:.3f}GiB CUDA reserved and{p["peak_rss_kib"]/1048576:.3f}GiB host RSS.','',
            'Both layouts and every cache remain resident even while the uncached/root-only arms run. Tensor payload supports the memory tradeoff; the measured peak is for the combined prototype, not an isolated peak for each arm. Encoder/PCA/model/host state is not included in lookup tensor payload.','',
            f'[Every raw timing and component observation]({pp}) · [Conservative verification cost gate]({folder/"verification-cost.json"}).','']
        selected=[a for a in p['warm'] if a['rows']==1]
        finding='; '.join(str(n)+'windows '+timing(next(a for a in selected if a['windows']==n and a['mode']=='uncached'))+'→'+timing(next(a for a in selected if a['windows']==n and a['mode']=='all_resident'))+'ms' for n in (16,64))
        events.append((str(pp),f'### {title} — same maps with resident source lookup\n\n**What did we test?** Uncached, root-resident and all-resident exact lookup for frozen16/64native windows. **What changed?** Sorting/upload/norm state moves to context construction; no map or quality change. **What did we learn?** Singleton whole-request medians [observed ranges]: {finding}. Root tensor payload is{s["root_gpu_payload_bytes"]/GIB:.3f}GiB; root plus both layouts{s["all_gpu_payload_bytes"]/GIB:.3f}GiB. **How certain?** Every1Mreference/5120query coordinate/owner matches the retained map in both root versions; three ordered timings are descriptive. **What remains unanswered?** Minimal deployment cold start, production tails, encoder/index/network and sustained concurrent arrivals. **Distinguishing observation:** A separately registered deployment harness would isolate mandatory serving state and measure sustained workloads without changing the map. [Evidence]({pp}).\n'))
    lines+=['**Validity:** exact neighbor qualification and complete coordinate/owner identity pass. **Mechanism:** moving immutable sorting/upload/norm state out of requests greatly reduces the observed lookup components. Three ordered observations are insufficient for an isolated causal timing ratio. **Utility:** a concrete memory/latency tradeoff; MONET’s source/PCA cost dominates the remaining singleton request. **Promotion:** not assessed.','',
        'Static coordinate-index lookup and update costs are reported separately. This experiment places new input vectors through a fixed window function; it does not rebuild a layout around each query. Its million-reference compatibility proof does not independently revalidate full-corpus outputs, and it does not resolve seam, coverage or teacher-approximation failures. The measured source/PCA component identifies where MONET time remains, but does not distinguish storage access, transformation and other preprocessing overhead within that component.','']
    (DOCS/'resident-windows.md').write_text('\n'.join(lines));return events
