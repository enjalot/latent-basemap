"""Fixed witnesses and one explicitly outcome-selected routing illustration."""
from .common import *
from . import anchor_quadrant_routing as experiment
import numpy as np


def run():
    experiment.validate()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    bindings=[];cases=[];figures=[]
    for support,count in [(2,1000000),(4,4000000)]:
        c=experiment.case(support,count)
        if not c['scores'].exists():continue
        routing=read(c['routes']);index=read(c['source_index']);scored=read(c['scores'])
        b=routing['inputs'];refs=experiment.inputs.array(b['reference_coordinates'])
        query=experiment.inputs.array(b['query_coordinates']);ids=experiment.inputs.array(b['ids'])
        owners=experiment.inputs.array(b['owner']);lo=experiment.inputs.array(b['lower']);hi=experiment.inputs.array(b['upper'])
        fine=experiment.inputs.array(index['arrays']['reference_cell'])
        base=read(scored['scores']['bulk12_replay']['path']);candidate=read(scored['scores']['anchor_quadrant050']['path'])
        assert base['truth']==candidate['truth'] and base['reference_count']==candidate['reference_count']==count
        ba={k:experiment.inputs.array(base['arrays'][k]) for k in ['coverage','recall','eligible_reference_count']}
        ca={k:experiment.inputs.array(candidate['arrays'][k]) for k in ['coverage','recall','eligible_reference_count','truth_offsets','truth_ids','truth_weights']}
        routes={a:{k:experiment.inputs.array(v) for k,v in routing['arms'][a].items()} for a in ['bulk12_replay','anchor_quadrant050']}
        delta=ca['coverage']-ba['coverage'];selected=[0,2048,4095,int(np.argmax(delta))]
        order=np.argsort(ids[:count],kind='stable');positions=order[np.searchsorted(ids[:count][order],ca['truth_ids'])]
        np.testing.assert_array_equal(ids[positions],ca['truth_ids'])
        sample=np.sort(np.random.default_rng(41025).choice(count,min(20000,count),replace=False))
        fig,axes=plt.subplots(2,2,figsize=(12,10));records=[]
        for ax,row in zip(axes.ravel(),selected):
            a,z=ca['truth_offsets'][row:row+2];truth=positions[a:z];weights=ca['truth_weights'][a:z]
            nodes={}
            for arm in routes:
                left,right=routes[arm]['window_node_offsets'][row:row+2]
                nodes[arm]=routes[arm]['window_node_ids'][left:right]
            boxes=[index['nodes'][int(i)] for arm in nodes for i in nodes[arm]]
            all_points=np.vstack([query[row],refs[truth],*[np.array([v['lo'],v['hi']]) for v in boxes]])
            low=all_points.min(0);high=all_points.max(0);span=np.maximum(high-low,1e-6);low-=span*.05;high+=span*.05
            visible=sample[((refs[sample]>=low)&(refs[sample]<=high)).all(1)]
            ax.scatter(refs[visible,0],refs[visible,1],s=1.2,color='.72',alpha=.45,rasterized=True)
            for arm,color,style in [('bulk12_replay','#666666','--'),('anchor_quadrant050','#8f4d9d','-')]:
                for node in nodes[arm]:
                    v=index['nodes'][int(node)];lower=np.array(v['lo']);upper=np.array(v['hi'])
                    ax.add_patch(Rectangle(lower,*(upper-lower),fill=arm=='anchor_quadrant050',facecolor='#8f4d9d',
                        alpha=.12 if arm=='anchor_quadrant050' else 1.,edgecolor=color,lw=1.2,ls=style))
                    if arm=='anchor_quadrant050':ax.add_patch(Rectangle(lower,*(upper-lower),fill=False,edgecolor=color,lw=1.2))
            original=int(owners[count+row]);ax.add_patch(Rectangle(lo[original],*(hi[original]-lo[original]),fill=False,edgecolor='#24557b',lw=2))
            inside=routes['anchor_quadrant050']['loaded_leaves'][row,fine[truth]]
            ax.scatter(refs[truth[inside],0],refs[truth[inside],1],s=50*weights[inside],color='#d28520',edgecolors='black',lw=.45,zorder=5)
            ax.scatter(refs[truth[~inside],0],refs[truth[~inside],1],s=50*weights[~inside],facecolors='none',edgecolors='#d28520',lw=1.5,zorder=5)
            ax.scatter(*query[row],marker='*',s=100,color='#be3038',edgecolors='white',lw=.4,zorder=6)
            tag='largest observed coverage gain' if row==selected[-1] and ax is axes.ravel()[-1] else 'fixed witness'
            ax.set_title(f"Query {row}: {tag}\ncoverage {100*ba['coverage'][row]:.1f}% → {100*ca['coverage'][row]:.1f}%; "
                f"payload {ba['eligible_reference_count'][row]:,} → {ca['eligible_reference_count'][row]:,}\n"
                f"requests {routes['bulk12_replay']['request_count'][row]} → {routes['anchor_quadrant050']['request_count'][row]}",fontsize=9)
            ax.set_xlim(low[0],high[0]);ax.set_ylim(low[1],high[1]);ax.set_aspect('equal',adjustable='box');ax.tick_params(labelsize=7)
            records.append(dict(query_row=row,query_id=int(ids[count+row]),selection=tag,
                base_coverage=float(ba['coverage'][row]),candidate_coverage=float(ca['coverage'][row]),
                base_payload=int(ba['eligible_reference_count'][row]),candidate_payload=int(ca['eligible_reference_count'][row]),
                base_requests=int(routes['bulk12_replay']['request_count'][row]),candidate_requests=int(routes['anchor_quadrant050']['request_count'][row])))
        fig.suptitle(f'Fixed windows: {support}M support / {count//1000000}M references',fontsize=15)
        fig.legend(handles=[Line2D([],[],color='#666666',ls='--',label='Original bulk12 requests'),
            Line2D([],[],color='#8f4d9d',label='Quadrant050 requests'),Line2D([],[],color='#24557b',lw=2,label='Mandatory original owner'),
            Line2D([],[],color='#be3038',marker='*',ls='',label='Query'),
            Line2D([],[],color='#d28520',marker='o',ls='',label='True neighbors: filled if loaded')],
            loc='upper center',bbox_to_anchor=(.5,.95),ncol=3,frameon=False,fontsize=8)
        fig.text(.5,.012,'All positions are unchanged. Gray context is a fixed 20,000-reference sample; all exact source-neighbor ties are drawn with weight-scaled markers.\nThe final panel is deliberately selected after outcomes and is illustrative. The other three query rows were fixed before evaluation.',ha='center',fontsize=8,color='.3')
        fig.subplots_adjust(left=.055,right=.985,bottom=.10,top=.82,wspace=.18,hspace=.52)
        for ext in ['png','svg']:
            path=ROOT/'delivery'/f'anchor-quadrant-windows-{c["key"]}.{ext}'
            fig.savefig(path,dpi=160,bbox_inches='tight');figures.append(bind(path))
        plt.close(fig)
        bindings.extend([bind(c[k]) for k in ['routes','source_index','scores']])
        cases.append(dict(key=c['key'],examples=records))
    lines=['# Fixed-window routing examples','',f'Observed {now()}. Reference positions, query positions and original owners are unchanged.','',
        'Gray dashed boxes show original bulk12 hierarchy requests. Purple boxes show the stronger fixed-quadrant selector; the blue rectangle is the original mandatory query owner. Filled orange markers are exact source-neighbor points included in the new union, while hollow markers remain outside. Marker sizes retain fractional truth-tie weights. Coordinates are shown in the map’s existing units.','',
        'Queries 0, 2048 and 4095 are the original fixed replay witnesses. The fourth example deliberately shows the largest observed coverage gain; it is selected after outcomes and is not a representative effect estimate. The [complete comparison](anchor-quadrant-routing.md) retains all 4,096 queries, all policies and every gate.','']
    for c in cases:lines+=['## '+c['key'],'',f'![Fixed-window examples](anchor-quadrant-windows-{c["key"]}.png)','']
    document=ROOT/'delivery/anchor-quadrant-windows.md';document.write_text('\n'.join(lines))
    write(ROOT/'reports/anchor-quadrant-gallery-latest.json',dict(status='complete',source=bind(__file__),inputs=bindings,
        cases=cases,figures=figures,document=bind(document),no_point_movement_or_gate_changes=True,observed_utc=now()))
    print('Quadrant window gallery',len(cases),'endpoint cases',flush=True)


if __name__=='__main__':run()
