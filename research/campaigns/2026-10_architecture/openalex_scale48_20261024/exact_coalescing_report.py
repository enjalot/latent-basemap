"""Mutable delivery for the closed R54 source-only feasibility screen."""
from .common import *
from . import exact_coalescing_feasibility as experiment
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run():
    r=read(experiment.OUT);delivery=ROOT/'delivery';rows=[]
    for c in r['records']:
        for v in c['summary']:rows.append(dict(case=c['key'],**v))
    csvpath=delivery/'exact-coalescing-feasibility.csv'
    with csvpath.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,ax=plt.subplots(figsize=(8,4.3),layout='constrained')
    for c in r['records']:
        ys=[c['original_mean_request_ratio_to_bulk12'],*[v['mean_request_ratio_to_bulk12'] for v in c['summary']]]
        ax.plot([0,.25,.5,1],ys,'o-',label=c['key'].replace('support','support ').replace('-ref',' / refs '))
        ax.annotate(f'{ys[-1]:.4f}',(1,ys[-1]),xytext=(5,0),textcoords='offset points',va='center',fontsize=9)
    ax.axhline(2,color='black',ls='--',lw=1,label='Frozen request limit')
    ax.set(xlabel='Fraction of unused bulk12 point allowance available for coalescing',ylabel='Mean requests / mean bulk12 requests',xlim=(-.03,1.16),title='Retaining every selected point cannot meet the 4M request limit')
    ax.set_xticks([0,.25,.5,1]);ax.grid(alpha=.2);ax.legend(fontsize=8,loc='lower left')
    for suffix in ['png','svg']:fig.savefig(delivery/f'exact-coalescing-feasibility.{suffix}',dpi=170)
    plt.close(fig)
    receipt=read(ROOT/'jobs/r54-source-coalescing-feasibility/receipt.json')
    lines=['# Exact coalescing under the original point cap','',
        'The source-only screen closes without new retrieval scoring. At 4M references, even the exact minimum request counts attainable while retaining every distance-kernel selected point exceed the frozen 2.0-times-bulk12 limit. The 2M-support result reaches 2.0117 and the 4M-support result reaches 2.0476. The preregistered feasibility rule therefore does not admit a retrieval round.','',
        '![Minimum request ratios at increasing slack](exact-coalescing-feasibility.png)','',
        '| Support / references | Original request ratio | Minimum ratio with full slack | Queries improved | Mean point ratio after coalescing |',
        '|---|---:|---:|---:|---:|']
    for c in r['records']:
        v=c['summary'][-1];lines.append(f"| {c['support']}M / {c['reference_count']//1000000}M | {c['original_mean_request_ratio_to_bulk12']:.6f} | {v['mean_request_ratio_to_bulk12']:.6f} | {v['changed_query_count']}/4096 | {v['mean_payload_ratio_to_bulk12']:.6f} |")
    lines +=['',
        'The dynamic program retains the lowest integer payload for each useful request count on the ancestor closure of the original selected cover. It chooses the fewest requests permitted by 25%, 50%, or 100% of each query’s unused point allowance. All selected points remain available, the mandatory owner remains complete, and no query exceeds its original bulk12 point cap or 8 requests. Reverse-order witnesses reproduce exactly.','',
        'The result is a lower bound for this fixed hierarchy, original selected sets and payload ceilings. It does not rule out changing optional selected points, changing the hierarchy, or using a different predictor. Source coverage cannot decrease, but narrow-budget recall could change through additional candidates; no new FFR or recall values were measured. Map coordinates, ownership and reference density are unchanged. The source predictor is the existing kernel, so its Brier and cross-entropy measurements are inherited, not newly improved.','',
        f"All four cells took {r['elapsed_seconds']:.3f} s inside the producer ({r['total_cpu_seconds']:.3f} process CPU seconds). The complete scheduled job used {receipt['wall_seconds']:.3f} s wall and{receipt['charged_cpu_seconds']:.3f} charged CPU seconds, including startup and validation. No GPU or fit was used. These are incremental coalescing costs; inherited source lookup, weight preparation and routing are separate.",'',
        'The independent qualification enumerated 790 selected sets on binary and multiway trees, checking 45,108 integer-budget/slack decisions against all antichain covers. It also checked deterministic reversal, malformed inputs, all four parent source identities and the bounded CPU-only job. This qualification covers source feasibility; the planned full scoring qualification was unnecessary after the frozen stop rule fired.','',
        'The unusual connection is to discrete tree pruning in vector quantization. [Kiang, Baker, Sullivan and Chiu (1992)](https://pubmed.ncbi.nlm.nih.gov/18296151/) describe additional discrete operating points beyond an earlier convex-hull pruning procedure. We consulted the primary abstract and [NASA record](https://ntrs.nasa.gov/citations/19920056187); our covering dynamic program was derived and checked independently. No retrieval guarantee is borrowed from that paper.','',
        '[All twelve source-policy rows](exact-coalescing-feasibility.csv) · [Frozen intent](../registrations/round54-exact-coalescing-intent-v1.json) · [Core qualification](../reports/exact-coalescing-core-qualification-v1.json) · [Feasibility registration](../registrations/round54-exact-coalescing-feasibility-v1.json) · [Bound result](../reports/exact-coalescing-feasibility/complete.json) · [Parent retrieval and predictor results](reconstruction-routing.md)','']
    path=delivery/'exact-coalescing-feasibility.md';path.write_text('\n'.join(lines))
    print('R54 delivery closed:',path,flush=True)


if __name__=='__main__':run()
