"""Matched source-only screens after racing, including every closed candidate."""
from .common import *
import csv
import io
import numpy as np


def run():
    from . import spatial_branch_search_pilot as branch,source_directed_ray_pilot as ray,bisector_vertex_pilot as vertex
    inputs=[];rows=[];costs=[];baseline=None
    for round_number,study in [(36,branch),(37,ray),(38,vertex)]:
        result=read(study.OUT);inputs+=[bind(study.OUT),bind(study.INTENT),bind(study.QUAL)]
        with np.load(result['arrays']['path']) as a:
            control=[a['rows'],a['race8to4_replay_coordinates'],a['race8to4_replay_statistics'][:,study.STAT_KEYS.index('proxy')]]
            if baseline is None:baseline=[v.copy() for v in control]
            else:
                for x,y in zip(baseline,control):np.testing.assert_array_equal(x,y)
        gates={r['arm']:r for r in result['candidates']}
        for arm,m in result['metrics'].items():
            if arm=='race8to4_replay':continue
            g=gates.get(arm)
            rows.append(dict(round=round_number,arm=arm,candidate=g is not None,source_proxy=m['mean_source_proxy'],
                source_gain=m['mean_proxy_gain'],improved_fraction=m['fraction_queries_improved'],
                incremental_CPU_seconds=m['CPU_seconds'],CPU_ratio_to_own_racing=m['CPU_ratio_to_replayed_racing'],
                own_racing_CPU_seconds=result['metrics']['race8to4_replay']['CPU_seconds'],
                projected_all_arm_full_wall=result['projected_shared_full_wall_seconds'],
                passed=None if g is None else g['pilot_gate_passed'],
                failed_guards='' if g is None else ', '.join(k for k,v in g['gate_components'].items() if not v)))
        for p in sorted((ROOT/'jobs').glob(f'r{round_number}-*/receipt.json')):
            j=read(p);costs.append(dict(round=round_number,job=p.parent.name,status=j['status'],
                wall_seconds=j['wall_seconds'],charged_cpu_seconds=j['charged_cpu_seconds']))
    tables={}
    for label,records in [('metrics',rows),('costs',costs)]:
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
        p=ROOT/'delivery'/f'query-search-pilots-{label}.csv';p.write_text(buf.getvalue());tables[label]=bind(p)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,ax=plt.subplots(figsize=(10,5.6));colors={36:'#267b72',37:'#8c529b',38:'#bd603a'}
    offsets={'site_beam4':(-8,-19),'fixed16x2':(-8,9),'vertex32':(6,-16),'branch128':(6,7),
        'vertex64':(6,-15),'normal32':(-5,-17)}
    for row in rows:
        color=colors[row['round']]
        ax.scatter(row['CPU_ratio_to_own_racing'],100*row['source_gain'],s=60,
            facecolor=color if row['candidate'] else 'white',edgecolor=color,linewidth=1.5)
        offset=offsets.get(row['arm'],(7,7))
        ax.annotate(row['arm'],(row['CPU_ratio_to_own_racing'],100*row['source_gain']),xytext=offset,
            textcoords='offset points',ha='right' if offset[0]<0 else 'left',fontsize=9)
    ax.axhline(.5,color='.4',linestyle=':',label='Minimum mean source gain');ax.axvline(1.,color='.4',linestyle=':')
    ax.set(xlim=(0,1.08),ylim=(-.015,.56),xlabel='Added search CPU / that round’s racing replay CPU',
        ylabel='Source-proxy gain (percentage points)',title='Three cheap source screens; no candidate clears the frozen gain gate')
    ax.grid(alpha=.15)
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],marker='o',linestyle='',color=c,label=f'Round {r}') for r,c in colors.items()]
    handles.append(Line2D([],[],marker='o',linestyle='',markerfacecolor='white',markeredgecolor='.4',label='Control'))
    ax.legend(handles=handles,loc='lower right',frameon=False,ncol=2)
    fig.text(.1,.025,'256 identical public-development queries · actual2M support ·1M references · unchanged parent map\nSource-anchor proxies only. Timers exclude shared lookup/preparation; cross-round conditions are not isolated.',fontsize=9,color='.3')
    fig.subplots_adjust(left=.1,right=.98,bottom=.22,top=.9);figures=[]
    for ext in ['png','svg']:
        p=ROOT/'delivery'/f'query-search-pilots.{ext}';fig.savefig(p,dpi=170,bbox_inches='tight');figures.append(bind(p))
    plt.close(fig)
    lines=['# Cheap query-search follow-ups','',f'Observed {now()}. Allthree rounds close at their source-only256-query pilots. No independent retrieval or4M extension is admitted.','',
        'The query positions, racing coordinates and baseline proxy arrays replay identically across rounds. The common mean source proxy is '+f'{float(baseline[2].mean()):.6f}'+'. Candidates need at least.005mean gain, at least2% improved queries, no more incremental CPU than their racing replay, a projected four-arm full-panel wall below900seconds, and zero owner violations. All original guards remain.','',
        '![Source quality versus incremental search CPU](query-search-pilots.png)','',
        '| Round | Arm | Source gain | Improved queries | CPU ratio | Failed guards |',
        '|---:|---|---:|---:|---:|---|']
    for r in rows:lines.append(f"| {r['round']} | {r['arm']} | {r['source_gain']:+.6f} | {100*r['improved_fraction']:.2f}% | {r['CPU_ratio_to_own_racing']:.3f} | {r['failed_guards'] or 'Control'} |")
    lines+=['','[Spatial rectangle search](spatial-branch-search.md) and [source-directed rays](source-directed-ray-search.md) retain their separate method and qualification records.','',
        '## Round38: nearby bisector intersections','',
        'The connection is [Lee’s order-k Voronoi cells and vertices (1982)](https://doi.org/10.1109/TC.1982.1676031). We take up to128stable nearest owner rows around the racing position, omit competitor coordinates coincident with source positives, and form source-positive/competitor bisectors. A normalized owner chart preserves their world-Euclidean equations; it does not replace the distance metric.','',
        'Vertex32 selects the32closest distinct bisectors, adds tile walls and probes their contained intersections and four nearby sectors. Vertex64 retains all32-line proposals and adds the64-line arrangement. Normal32 instead follows the selected normals with the existing line-event search. Every proposal gets the exact original score and ties retain racing. Near-parallel intersections and tiny crossings are skipped and counted; these bounded proposals do not construct an exact Voronoi diagram or certify an optimum.','',
        'Qualification replays an independent scalar intersection/sector oracle,2240world-distance identities in anisotropic and translated charts, stable pool and duplicate ordering, containment, exact scorer and reversed requests,64-superset monotonicity, complete ties, empty pools and bounded work. Dispatch then replays three real parent queries and the complete synthetic spawned pipeline before the real pilot.','',
        'Vertex32 gains.001302 and improves1.953% ofqueries, failing both gain and improved-fraction guards. Vertex64 gains.002604 and improves3.516%, failing the gain guard. Their incremental CPU ratios.1249/.6173 pass; normal32 gains.003125 at.9190. Projected four-arm full-panel wall is229.751seconds. The larger geometric search still does not clear the source-quality gate.','',
        '[Round38 intent](../registrations/round38-bisector-vertex-search-intent-v1.json) · [Core qualification](../reports/bisector-vertex-core-qualification-v1.json) · [Pilot qualification](../reports/bisector-vertex-search-pilot-qualification-v1.json) · [All metrics](query-search-pilots-metrics.csv) · [Charged jobs](query-search-pilots-costs.csv)','',
        'These are fitting-proxy results, not independent B15, FFR or density effects. Reference density, shape, corrected tissue and ownership remain identical to the parent. Pointwise development analyses do not correct adaptive selection, multiple comparisons, seeds or datasets. Protected/test numerical outcomes stay closed.','']
    doc=ROOT/'delivery/query-search-pilots.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/query-search-pilots-delivery-latest.json',dict(status='complete',inputs=inputs,tables=tables,figures=figures,
        document=bind(doc),source=bind(Path(__file__)),identical_query_baselines_replayed=True,observed_utc=now()))
    print('Three source pilots delivered;9arms, all gates and charged jobs retained.',flush=True)


if __name__=='__main__':run()
