"""Standalone finite-threshold/cutoff mechanism figure."""
from .common import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run():
    fig,axes=plt.subplots(1,2,figsize=(11.4,5.5),layout='constrained');bindings=[];data=[];floor=1e-10
    labels=['FP32\nold bracket','FP64\nsame bracket','FP64\nnew bracket','Cutoff taper\nnew FP64 bracket']
    for ax,(ds,title) in zip(axes,[('openalex','OpenAlex'),('monet','MONET')]):
        p=ROOT/'hierarchy'/ds/'root-cutoff-diagnostic-v1/diagnostic.json';bindings.append(bind(p));v=read(p)
        old={s['path']:s for s in v['old_fp32_brackets']};new={}
        for rec in v['paths']:
            if rec['status'] not in ('bounded_complete','precision_stop'):continue
            rows=[s for s in v['snapshots'] if s['path']==rec['path']]
            if rows:new[rec['path']]=rows[-1]
        cohort=sorted(set(old)&set(new));assert len(cohort)>0
        values=np.array([[old[i]['fp32_root_gap'],old[i]['original_kernel_root_gap'],new[i]['original_kernel_root_gap'],new[i]['tapered_kernel_root_gap']] for i in cohort])
        q=np.quantile(values,[.1,.5,.9],axis=0)
        for j,color in enumerate(['#b36b50','#6884a4','#386d97','#438475']):
            lo,m,hi=np.maximum(q[:,j],floor);ax.errorbar(j,m,yerr=[[m-lo],[hi-m]],fmt='o',color=color,capsize=5,ms=6)
        ax.set_xticks(range(4),labels);ax.set_yscale('log');ax.set_ylim(5e-11,1);ax.set_ylabel('Finite overview-coordinate gap');ax.set_title(f'{title} · {len(cohort)} shared completed paths');ax.grid(axis='y',alpha=.15)
        data.append(dict(dataset=ds,paths=cohort,quantiles_10_50_90=q.tolist()))
    fig.suptitle('Precision relocates the transition; removing cutoff weight removes the measured jump',fontsize=13)
    fig.supxlabel('Markers: medians. Whiskers: 10th–90th path percentiles, not confidence intervals. Zero is displayed at10⁻¹⁰.\nTaper uses the same FP64 neighbors and brackets; it changes ownership and is not a validated replacement map.',fontsize=9)
    out=DOCS/'figures';svg=out/'root-cutoff-diagnostic-v1.svg';png=out/'root-cutoff-diagnostic-v1.png';assert not svg.exists() and not png.exists()
    fig.savefig(svg);fig.savefig(png,dpi=150);plt.close(fig)
    immutable(out/'root-cutoff-diagnostic-v1.sources.json',dict(renderer=bind(__file__),sources=bindings,plot_data=data,figure=bind(svg),preview=bind(png),created_utc=now()))
    immutable(ROOT/'accounting/root-cutoff-diagnostic-figure-v1.json',dict(category='preparation',card='U6',cpu_seconds=20.,gpu_stage_seconds=0.,created_utc=now(),scope='Standalone precision threshold and cutoff-weight mechanism figure.'))
    print(png)


if __name__=='__main__':run()
