"""Separate metric columns for the matched2M/4M frozen-support screen."""
from .common import *
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def run():
    path=ROOT/'reports/support-heldout-frontier-v1.json';r=read(path);assert r['status']=='complete'
    rows=[]
    for v in r['records']:
        row=dict(model=v['name'],insertion=v['method'],training_support_rows=v['training_rows'],owners=v['owners'],
            occupancy='fermi' in v['name'],quality_nondominated=v['nondominated_quality'],reference_rows=1000000)
        for label,value in zip(['B15','B250','B2000','FFR_0.01pct','FFR_0.1pct','FFR_1pct'],v['global_recall']):row[label]=value
        row.update(source_distance_excess_mean=v['source_distance_excess']['summary']['mean'],
            density_spearman=v['density']['primary']['spearman'],tile_coverage=v['tile']['coverage']['mean'],
            mean_tile_loading=v['tile']['loading']['mean'],zero_B15_fraction=v['zero_fraction'][0],score=v['score']['path'])
        rows.append(row)
    conditions=[(2000000,512),(4000000,512),(4000000,1024)]
    definitions=[('B15','B15: source top-15 recovered',True),('B2000','B2000: source top-15 recovered',True),
        ('source_distance_excess_mean','Mean source-distance excess (lower is better)',False),
        ('density_spearman','Density-v3 Spearman (diagnostic)',False),
        ('tile_coverage','Source neighbors inside assigned tile',True),('mean_tile_loading','Mean references loaded per query tile',False)]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'svg.fonttype':'none','font.family':'DejaVu Sans'})
    fig,axes=plt.subplots(3,2,figsize=(12,10));x=np.arange(3)
    for ax,(field,title,percent) in zip(axes.flat,definitions):
        for occ,color,label,offset in [(False,'#37699a','Cold 1,000',-.17),(True,'#23856c','Cold + occupancy',.17)]:
            values=[]
            for m,k in conditions:
                matches=[v for v in rows if v['insertion']=='world_bce256_f32' and v['training_support_rows']==m and v['owners']==k and v['occupancy']==occ]
                assert len(matches)==1;values.append(matches[0][field])
            ax.bar(x+offset,values,width=.32,color=color,label=label)
        ax.set_xticks(x,['2M support\n512 tiles','4M support\n512 tiles','4M support\n1,024 tiles'])
        ax.set_title(title,fontsize=11);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        if percent:ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        # Zero baselines keep the size of the differences honest.
        ax.set_ylim(bottom=0)
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,ncol=2,loc='upper center',bbox_to_anchor=(.5,.953),frameon=False)
    fig.suptitle('More support and smaller tiles have different tradeoffs',fontsize=15,y=.99)
    fig.text(.08,.035,'Fixed 1M unseen references and 4,096 public queries; both inserted independently into frozen training-only support.\nFigure: canonical 256-step BCE insertion, the five nondominated screen cells plus one matched occupancy control.\nBars are means; paired identity-family intervals are retained in the comparison reports. Density is not a layout-quality gate.\nCSV contains all 18 insertion-screen conditions. Reference-refitted 28% results use a different fitting protocol.',fontsize=9,color='.3')
    fig.subplots_adjust(left=.08,right=.98,bottom=.18,top=.89,wspace=.27,hspace=.48)
    out=ROOT/'delivery';artifacts=[]
    for extension in ['png','svg']:
        p=out/('actual-support-heldout-screen.'+extension);fig.savefig(p,dpi=170);artifacts.append(bind(p))
    plt.close(fig);cp=out/'actual-support-heldout-screen.csv'
    with cp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    artifacts.append(bind(cp))
    write(ROOT/'reports/actual-support-heldout-figure-v1.json',dict(status='complete',input=bind(path),artifacts=artifacts,
        all18conditions_exported=True,displayed_conditions=6,source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':run()
