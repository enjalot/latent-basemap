"""Complete audited scale-level endpoints, effects and transition diagnostics."""
import itertools,time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H,read,write,now,sha
import report_figures_hierarchy_followups as p

OUT=H/'report-figures-scale-levels-v1'
STUDY=H/'monet-scale-levels-v1'
WINDOWS=[0,4,8,12]
CASES=['full_unit','whole250_restart','whole250_long','two_levels','three_levels']
LABELS=['Whole 1M · 200N','Whole restart · 250N','Whole long continuation · 250N','Two levels · ≤250N','Three levels · ≤250N']
COLORS=['#8a959e','#24749e','#3f8b79','#b07736','#793d91']

def run():
    tick=time.monotonic();p.OUT=OUT;intent=read(H/'report-figures-scale-levels-intent-v1.json');write(OUT/'contract.json',intent)
    for path,digest in intent['input_sha256'].items():p.bind(path,digest)
    s=p.wait(STUDY);audit=p.wait(H/'monet-scale-levels-audit-v1');assert audit['all72metrics_and256draws_reproduced'] and audit['all_gates_reproduced'];p.bind(STUDY/'summary.json',audit['study_summary_sha256'])
    values={d:{w:{panel:{case:p.array(STUDY/f'{d}d-w{w:02d}'/f'{case}-{panel}-recall.f64.npy') for case in CASES} for panel in ['regional1m','global']} for w in WINDOWS} for d in [2,3]}
    for d in [2,3]:
        for panel in ['regional1m','global']:
            for case in CASES:np.testing.assert_allclose(np.concatenate([values[d][w][panel][case] for w in WINDOWS]).mean(0),s['means'][str(d)][panel][case],atol=5e-14,rtol=0)
    delta=np.concatenate([np.stack([(values[x['dimension']][w][x['panel']][x['candidate']]-values[x['dimension']][w][x['panel']][x['control']]).mean(0) for w in WINDOWS]) for x in s['comparisons']],axis=1)
    np.testing.assert_array_equal(delta,p.array(STUDY/'regional-differences.f64.npy'));draws=np.array(list(itertools.product(range(4),repeat=4)));boot=delta[draws].mean(1);np.testing.assert_array_equal(boot,p.array(STUDY/'bootstrap-exact-regional.f64.npy'));ci=np.quantile(boot,[.025/72,1-.025/72],axis=0).T
    for i,x in enumerate(s['comparisons']):np.testing.assert_allclose(delta[:,3*i:3*i+3].mean(0),x['difference'],atol=5e-14,rtol=0);np.testing.assert_array_equal(ci[3*i:3*i+3],x['family95_intervals'])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,2,figsize=(12.5,8.8),sharey=True)
    for row,panel in enumerate(['regional1m','global']):
        for col,d in enumerate([2,3]):
            ax=axes[row,col]
            for j,(case,label,color) in enumerate(zip(CASES,LABELS,COLORS)):ax.plot(np.arange(3)+(j-2)*.09,100*np.array(s['means'][str(d)][panel][case]),'o' if j<3 else 's',color=color,label=label,markersize=5)
            ax.set(xticks=np.arange(3),xticklabels=['B15\n48K for both policies','B250\n200K for three levels','B2,000\n1M for both policies'],title=f'{d}D · {"regional 1M" if row==0 else "global"} source truth',ylim=(0,85));p.style(ax)
            if col==0:ax.set_ylabel('Source top-15 recovered (%)')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.95),ncol=2,frameon=False,fontsize=9);fig.suptitle('MONET: fixed zoom levels across 48K, 200K and 1M maps',y=.99,fontsize=15)
    fig.subplots_adjust(left=.085,right=.98,top=.78,bottom=.18,wspace=.16,hspace=.50)
    fig.text(.085,.035,'Four fixed regions per dimension; all 1,024 old development queries, with exact global truth among 101.08M eligible references.\nThe two-level policy uses 1M at B250. Different budget endpoints use different views; they do not form a nested neighbor ranking.\nBoth 250N controls cover the total training cost of all three levels. Exploratory recipe with differing old optimizers; no fresh confirmation.',fontsize=9,color='#48545c');p.save(fig,'monet-scale-level-endpoints')
    fig,axes=plt.subplots(2,2,figsize=(14,9.2),sharey=True)
    labels=['Two levels − whole 200N','Two levels − restart 250N','Two levels − long 250N','Three levels − whole 200N','Three levels − restart 250N','Three levels − long 250N']
    for row,panel in enumerate(['regional1m','global']):
        for col,d in enumerate([2,3]):
            ax=axes[row,col];items=[x for x in s['comparisons'] if x['dimension']==d and x['panel']==panel];assert len(items)==6
            for k,(budget,color) in enumerate(zip([15,250,2000],['#24749e','#3f8b79','#b07736'])):
                mean=100*np.array([x['difference'][k] for x in items]);interval=100*np.array([x['family95_intervals'][k] for x in items]);ax.errorbar(mean,np.arange(6)+(k-1)*.17,xerr=np.stack([mean-interval[:,0],interval[:,1]-mean]),fmt='o',capsize=3,color=color,label=f'B{budget:,}')
            ax.axvline(0,color='#48545c',linewidth=1);ax.set(yticks=np.arange(6),yticklabels=labels,ylim=(5.5,-.5),xlabel='Change in recovery (percentage points)',title=f'{d}D · {"regional 1M" if row==0 else "global"} source truth');p.style(ax)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.62,.95),ncol=3,frameon=False);fig.suptitle('MONET: all scale-level policy comparisons',y=.99,fontsize=15);fig.subplots_adjust(left=.28,right=.98,top=.84,bottom=.18,wspace=.20,hspace=.40)
    fig.text(.08,.035,'All 256 paired regional resamples; intervals adjusted across the complete 72-metric family. Four fixed regions per dimension.\nPrimary lead requires three levels to pass both panels against both 250N controls, including broad/cohort retention and regional consistency.\nB2,000 equals the original whole200N geometry by construction. Exposed development and a regional multi-view prototype; no production promotion.',fontsize=9,color='#48545c');p.save(fig,'monet-scale-level-effects')
    fig,axes=plt.subplots(1,2,figsize=(12.4,6.5),sharey=True)
    for ax,d in zip(axes,[2,3]):
        regions=[r for r in s['regions'] if r['dimension']==d]
        for j,(metric,color,label) in enumerate([('rms','#24749e','RMS movement'),('p95','#b07736','95th percentile movement')]):
            for transition in [0,1]:
                y=[r['transitions'][transition]['normalized_displacement'][metric] for r in regions];ax.scatter(np.arange(4)*2+transition+(j-.5)*.10,y,color=color,marker='o' if j==0 else 's',s=35,label=label if transition==0 else None)
        ax.set(xticks=np.arange(8),xticklabels=[f'w{w:02d}\n48K→200K' if k==0 else f'w{w:02d}\n200K→1M' for w in WINDOWS for k in [0,1]],title=f'{d}D',xlabel='Training-only transition (region and scale)',ylim=(0,None));ax.tick_params(axis='x',labelsize=8);p.style(ax)
    axes[0].set_ylabel('Displacement / larger-map RMS radius');handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.92),ncol=2,frameon=False);fig.suptitle('MONET: movement between independently fitted scales',y=.99,fontsize=15);fig.subplots_adjust(left=.095,right=.98,top=.78,bottom=.27,wspace=.15)
    fig.text(.095,.045,'Uniform similarity uses shared training IDs only; source quality and queries do not determine alignment. No transition acceptance gate.\nThree levels retain N48K + N200K + N1M coordinates and IDs, including duplicates across levels, and require up to three query placements.\nPairwise transition fits do not establish global layout consistency or a seamless browser animation. Retrieval uses the original frames.',fontsize=9,color='#48545c');p.save(fig,'monet-scale-level-transitions')
    write(OUT/'figure-data.json',{'means':s['means'],'comparisons':s['comparisons'],'primary_dimension_lead':s['primary_dimension_lead'],'costs_and_transitions':[{k:r[k] for k in ['dimension','window','rows','costs','transitions']} for r in s['regions']]});write(OUT/'input-bindings.json',p.BINDINGS)
    write(OUT/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'study_summary_sha256':sha(STUDY/'summary.json'),'audit_summary_sha256':sha(H/'monet-scale-levels-audit-v1/summary.json'),'input_bindings_sha256':sha(OUT/'input-bindings.json'),'figure_data_sha256':sha(OUT/'figure-data.json'),'files':{f.name:sha(f) for f in OUT.iterdir() if f.suffix in ['.png','.svg']},'visual_review_pending':True,'scope':'All frozen scale policies, controls and family decisions; complete independent audit required before rendering.'})

if __name__=='__main__':
    with threadpool_limits(limits=2):run()
