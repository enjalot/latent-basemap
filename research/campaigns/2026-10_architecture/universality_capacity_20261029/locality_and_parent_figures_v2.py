"""One-time figures from completed H33/H34/H35 summaries; no new estimates."""
from .common import *
import resource
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


COLORS = ['#246b9c', '#d26b26']


def output(fig, stem, sources, points, scope):
    folder = DOCS/'figures'; folder.mkdir(exist_ok=True)
    for suffix in ('.svg', '.png', '.sources.json'):
        assert not (folder/(stem+suffix)).exists(), 'Create a new figure identity for revisions'
    fig.savefig(folder/(stem+'.svg'), metadata={'Date': None})
    fig.savefig(folder/(stem+'.png'), dpi=160)
    plt.close(fig)
    immutable(folder/(stem+'.sources.json'), dict(status='complete', revision=2, renderer=bind(__file__),
        sources=[bind(p) for p in sources], plotted_values=points, scope=scope,
        matplotlib=matplotlib.__version__, outputs=[bind(folder/(stem+s)) for s in ('.svg', '.png')], created_utc=now()))


def errors(record, indices):
    mean=np.asarray(record['mean'])[indices]*100
    ci=np.asarray(record['ci95_percentile'])[indices]*100
    return mean,np.stack([mean-ci[:,0],ci[:,1]-mean]),ci


def locality():
    fig,axes=plt.subplots(2,2,figsize=(11,8.2));sources=[];points=[]
    for col,(ds,title) in enumerate((('openalex','OpenAlex'),('monet','MONET'))):
        p=ROOT/'hierarchy'/ds/'locality-target-v1/contrasts.json';sources.append(p);unseen=read(p)
        p=ROOT/'hierarchy'/ds/'locality-roundtrip-v1/contrasts.json';sources.append(p);training=read(p)
        assert unseen['scientific_status']==training['scientific_status']=='complete'
        for j,(target,label) in enumerate((('fixed64','Fixed64 − fixed15'),('radius64','Capped radius − fixed15'))):
            c=next(c for c in unseen['comparisons'] if c['population']=='4000000' and c['name']==target+'_minus_fixed15')
            means,err,ci=errors(c['groups']['all'],[0,1,2]);x=np.arange(3)+(j-.5)*.16
            axes[0,col].errorbar(x,means,yerr=err,fmt='o',capsize=3,color=COLORS[j],label=label)
            points.append(dict(dataset=ds,population='unseen4M',contrast=c['name'],mean_pp=means.tolist(),ci95_pp=ci.tolist()))
            cs=[next(c for c in training['comparisons'] if c['name']==name) for name in
                (target+'_minus_fixed15_fitted',target+'_minus_fixed15_attraction',target+'_placement_interaction')]
            means=np.array([100*c['groups']['all']['mean'][0] for c in cs]);ci=np.array([c['groups']['all']['ci95_percentile'][0] for c in cs])*100
            axes[1,col].errorbar(x,means,yerr=np.stack([means-ci[:,0],ci[:,1]-means]),fmt='o',capsize=3,color=COLORS[j])
            points.append(dict(dataset=ds,population='512equal-window-training',contrasts=[c['name'] for c in cs],mean_pp=means.tolist(),ci95_pp=ci.tolist()))
        axes[0,col].set(title=title+' · unseen queries, 4M references',xticks=[0,1,2],xticklabels=['B15','B250','B2000'],ylim=(-2.6,1.4))
        axes[1,col].set(title=title+' · training-point diagnosis, B15',xticks=[0,1,2],xticklabels=['Fitted','Reinserted','Placement\ninteraction'],ylim=(-6.5,3.0))
        for ax in axes[:,col]:
            ax.axhline(0,color='#555555',lw=.8);ax.grid(axis='y',alpha=.17);ax.spines[['top','right']].set_visible(False)
            ax.set_xlim(-.4,2.4)
    axes[0,0].set_ylabel('Change in recovery, percentage points');axes[1,0].set_ylabel('Change in B15 recovery, percentage points')
    fig.suptitle('Broader targets lose fine detail already in fitted geometry',fontsize=16,y=.98)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.945),ncol=2,frameon=False)
    fig.subplots_adjust(top=.85,bottom=.24,hspace=.58,wspace=.25)
    fig.text(.06,.035,'Top: 1,024 exposed unseen query families. Bottom: 512 equal-window training probes that influenced the fit.\nInteraction = (new reinsertion − new fitted) − (old reinsertion − old fitted). Separate populations; no causal generalization gap.\nBars: conditional 95% family intervals. Fixed fits; source-neighbor targets and self exclusion follow each registered study.',fontsize=9,linespacing=1.5)
    sources += [ROOT/'registrations'/n for n in ('hierarchy-locality-target-v1.json','hierarchy-locality-roundtrip-v1.json')]
    output(fig,'locality-fit-insertion-v2',sources,points,'Completed H33 unseen and separate H35 training diagnostics. No new bootstrap, selection, fit or quality gate.')


def parents():
    fig,axes=plt.subplots(1,2,figsize=(11,6.2));sources=[];points=[]
    styles=[('baseline','Rigid parent alignment','#666666','o'),('parent','Translate parent groups: parent target',COLORS[0],'s'),('fine','Translate parent groups: child target',COLORS[1],'^')]
    for ax,(ds,title) in zip(axes,(('openalex','OpenAlex'),('monet','MONET'))):
        p=ROOT/'hierarchy'/ds/'parent-group-offsets-v1/seams.json';sources.append(p);v=read(p)
        c=next(c for c in v['adjacency_classes'] if c['kind']=='cross_parent');assert c['scientific_status']=='complete'
        values={a['arm']:a['groups']['all']['mean_intervals'] for a in c['arms']}
        for arm,label,color,marker in styles:
            g=values[arm];x,y=g['mean'][4],g['mean'][0];cx,cy=np.array(g['ci95_percentile'])[ [4,0] ]
            ax.errorbar(x,y,xerr=np.array([[x-cx[0]],[cx[1]-x]]),yerr=np.array([[y-cy[0]],[cy[1]-y]]),
                fmt=marker,color=color,capsize=3,ms=7,label=label)
            points.append(dict(dataset=ds,arm=arm,owner_overview=x,fine_seam=y,ci95_owner_overview=cx.tolist(),ci95_fine_seam=cy.tolist(),families=g['families']))
        b,a=values['baseline']['mean'],values['parent']['mean']
        ax.annotate('',xy=(a[4]-.025,a[0]+.025),xytext=(b[4]+.025,b[0]-.025),arrowprops=dict(arrowstyle='->',color='#999999',lw=1.2))
        ax.set(title=f'{title} · {c["eligible_queries"]:,} eligible families',xlabel='Owner / overview disagreement (overview RMS)',xlim=(.05,.86),ylim=(0,.65))
        ax.grid(alpha=.16);ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Cross-parent fine seam (overview RMS)')
    fig.suptitle('Smaller cross-parent seams, larger disagreement with the overview',fontsize=15,y=.98)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.92),ncol=1,frameon=False,fontsize=9)
    fig.subplots_adjust(top=.70,bottom=.27,wspace=.25)
    fig.text(.06,.035,'Lower is better on both axes. Translations use training correspondences disjoint from these exposed query families.\nWithin-parent and child-parent vectors, raw lookup coordinates and ownership stay fixed. Bars: marginal conditional 95% family intervals.\nThese are same-point chart discrepancies, not observed navigation jumps or a continuous-seam guarantee.',fontsize=9,linespacing=1.5)
    sources.append(ROOT/'registrations/hierarchy-parent-group-offsets-v1.json')
    output(fig,'parent-group-offsets-v2',sources,points,'Completed H34 cross-parent discrepancies and overview displacement. Original fixed frames; no new optimization or acceptance threshold.')


if __name__=='__main__':
    before=resource.getrusage(resource.RUSAGE_SELF)
    locality();parents()
    after=resource.getrusage(resource.RUSAGE_SELF)
    immutable(ROOT/'accounting/locality-parent-figures-v2.json',dict(category='evaluation',card='shared',
        cpu_seconds=max(15.,after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime),gpu_stage_seconds=0.,
        scope='Render two figures from existing completed summaries; no new statistical estimates.',created_utc=now()))
