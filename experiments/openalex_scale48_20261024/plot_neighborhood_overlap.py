"""Descriptive snapshots of the fixed Fineweb matched-neighborhood audit."""
from .common import *
from .neighborhood_overlap_source import REG
from .neighborhood_overlap_maps import output
import csv
import io
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run():
    reg=read(REG);records=[];inputs=[];pending=[]
    for c in reg['conditions']:
        p=output(c['key'])
        if not p.exists():pending.append(c['key']);continue
        r=read(p);assert r['status']=='complete' and r['condition']==c and r['registration']==bind(REG)
        b=r['per_query'];assert bind(b['path'])==b;value=np.load(b['path']);s=r['family_summary']
        assert value.shape==(128,len(reg['ks']),len(reg['statistics']))
        np.testing.assert_allclose(value.mean(0).ravel(),s['mean'],rtol=0,atol=2e-14)
        records.append(dict(condition=c,summary=s));inputs.append(bind(p))
    assert records
    tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    stem=ROOT/'delivery'/('fineweb-neighborhood-overlap-'+tag)
    colors={524288:'#777777',2000000:'#356bb5',4000000:'#cc653e'}
    labels={524288:'512K training',2000000:'2M training',4000000:'4M training'}
    fig,axes=plt.subplots(1,3,figsize=(12.5,4.5),sharey=True,constrained_layout=True)
    ceilings=[]
    for ax,method in zip(axes,['N2','U2-d','U2-n60']):
        rows=sorted([r for r in records if r['condition']['method']==method],key=lambda r:r['condition']['training_rows'])
        for row in rows:
            n=row['condition']['training_rows'];s=row['summary'];mean=np.asarray(s['mean']).reshape(len(reg['ks']),-1)
            ci=np.asarray(s['ci95']).reshape(2,len(reg['ks']),-1)
            ax.plot(reg['ks'],mean[:,0]*100,'o-',color=colors[n],label=labels[n])
            ax.fill_between(reg['ks'],ci[0,:,0]*100,ci[1,:,0]*100,color=colors[n],alpha=.15)
            ceilings.extend(mean[:,2].tolist())
        absent=[labels[n] for n in colors if n not in [r['condition']['training_rows'] for r in rows]]
        ax.set_title(method+('\nPending: '+', '.join(absent) if absent else ''),fontsize=11)
        ax.set_xscale('log',base=4);ax.set_xticks(reg['ks'],['15','64','256','1,024','4,096'])
        ax.set_xlabel('Matched source and map neighborhood size K');ax.grid(alpha=.18);ax.legend(fontsize=8)
    axes[0].set_ylabel('Expected source-neighborhood recovery (%)')
    fig.suptitle('Fineweb: local-to-intermediate neighborhood preservation\n'
        '128 fixed public queries · fixed heldout 1M references · paired-family 95% intervals',fontsize=12)
    fig.supxlabel(f"Source tie ceilings span {100*min(ceilings):.2f}–{100*max(ceilings):.2f}%. "
        'Normalized-source Euclidean diagnostic; canonical B2000 instead recovers source top15.',fontsize=9)
    for suffix in ['.png','.svg']:fig.savefig(stem.with_suffix(suffix),dpi=160)
    plt.close(fig)
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=['method','training_rows','reference_count','query_count','k','metric','mean','ci95_low','ci95_high']);writer.writeheader()
    for r in records:
        s=r['summary']
        for ki,k in enumerate(reg['ks']):
            for si,stat in enumerate(reg['statistics']):
                j=ki*len(reg['statistics'])+si
                writer.writerow(dict(method=r['condition']['method'],training_rows=r['condition']['training_rows'],
                    reference_count=1000000,query_count=128,k=k,metric=stat,mean=s['mean'][j],ci95_low=s['ci95'][0][j],ci95_high=s['ci95'][1][j]))
    stem.with_suffix('.csv').write_text(stream.getvalue())
    report=ROOT/'reports'/('fineweb-neighborhood-overlap-figure-'+tag+'.json')
    immutable(report,dict(status='complete',registration=bind(REG),inputs=inputs,pending_conditions=pending,
        missing_conditions_not_imputed=True,source=bind(Path(__file__)),artifacts=[bind(stem.with_suffix(s)) for s in ['.png','.svg','.csv']],
        scope=reg['scope'],uncertainty=reg['uncertainty'],completed_utc=now()))
    print(json.dumps(dict(figure=str(stem.with_suffix('.png')),report=str(report),complete=len(records),pending=len(pending))))


if __name__=='__main__':run()
