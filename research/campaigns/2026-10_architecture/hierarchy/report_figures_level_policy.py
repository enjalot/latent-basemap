"""Audited fixed zoom endpoints, matched controls and transition costs."""
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha
import report_figures_hierarchy_followups as p

OUT=H/'report-figures-level-policy-v1'
STUDY=H/'monet-level-policy-v1'
CASES=['coarse200','whole300_restart','whole300_long','source_levels','parent_levels']
LABELS=['Coarse view · 200N','Whole restart · 300N','Whole long continuation · 300N','Source-routed two levels · ≤300N','Parent-routed two levels · ≤300N']
COLORS=['#8a959e','#24749e','#3f8b79','#793d91','#b07736']

def run():
    tick=time.monotonic(); p.OUT=OUT; intent=read(H/'report-figures-level-policy-intent-v1.json'); write(OUT/'contract.json',intent)
    for path,digest in intent['input_sha256'].items(): p.bind(path,digest)
    summary=p.wait(STUDY); audit=p.wait(H/'monet-level-policy-audit-v1'); assert audit['all_gates_reproduced'] and audit['all100000_explicit_draws_reproduced']
    p.bind(STUDY/'summary.json',audit['study_summary_sha256'])
    values={d:{w:{panel:{case:p.array(STUDY/f'{d}d-w{w:02d}'/f'{case}-{panel}-recall.f64.npy') for case in CASES} for panel in ['regional','global']} for w in range(16)} for d in [2,3]}
    for d in [2,3]:
        for panel in ['regional','global']:
            for case in CASES: np.testing.assert_allclose(np.concatenate([values[d][w][panel][case] for w in range(16)]).mean(0),summary['means'][str(d)][panel][case],atol=5e-14,rtol=0)
    delta=np.concatenate([np.stack([(values[x['dimension']][w][x['panel']][x['candidate']]-values[x['dimension']][w][x['panel']][x['control']]).mean(0) for w in range(16)]) for x in summary['comparisons']],axis=1)
    np.testing.assert_array_equal(delta,p.array(STUDY/'regional-differences.f64.npy')); boot=p.array(STUDY/'bootstrap-regional-differences.f64.npy'); ci=np.quantile(boot,[.025/72,1-.025/72],axis=0).T
    for i,x in enumerate(summary['comparisons']):
        np.testing.assert_allclose(delta[:,3*i:3*i+3].mean(0),x['difference'],atol=5e-14,rtol=0); np.testing.assert_array_equal(ci[3*i:3*i+3],x['family95_intervals'])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,2,figsize=(12.5,8.7),sharey=True)
    for row,panel in enumerate(['regional','global']):
        for col,d in enumerate([2,3]):
            ax=axes[row,col]
            for j,(case,label,color) in enumerate(zip(CASES,LABELS,COLORS)):
                xx=np.arange(3)+(j-2)*.09; yy=100*np.asarray(summary['means'][str(d)][panel][case]); ax.plot(xx,yy,'o' if j<3 else 's',color=color,label=label,markersize=5)
            ax.set(xticks=np.arange(3),xticklabels=['B15\nfine view for policies','B250\ncoarse view','B2,000\ncoarse view'],title=f'{d}D · {panel} source truth',ylim=(0,100)); p.style(ax)
            if col==0:ax.set_ylabel('Source top-15 recovered (%)')
    handles,labels=axes[0,0].get_legend_handles_labels(); fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.95),ncol=2,frameon=False,fontsize=9)
    fig.suptitle('MONET: fixed levels for tight and broad neighborhoods',y=.99,fontsize=15)
    fig.subplots_adjust(left=.085,right=.98,top=.78,bottom=.18,wspace=.16,hspace=.50)
    fig.text(.085,.035,'Sixteen fixed ~48K regions per dimension; 4,096 old development queries and 512 original global probes.\nEach policy switches views at the declared budget; these points do not form one distance function or nested neighbor ranking.\nFlat controls receive 300N row-epochs; policies use ≤300N because child-epoch rounding leaves a small slack. No fresh confirmation.',fontsize=9,color='#48545c'); p.save(fig,'monet-level-policy-endpoints')
    fig,axes=plt.subplots(2,2,figsize=(14,9.2),sharey=True)
    labels=['Source levels − coarse 200N','Source levels − restart 300N','Source levels − long 300N','Parent levels − coarse 200N','Parent levels − restart 300N','Parent levels − long 300N']
    for row,panel in enumerate(['regional','global']):
        for col,d in enumerate([2,3]):
            ax=axes[row,col]; items=[x for x in summary['comparisons'] if x['dimension']==d and x['panel']==panel]; assert len(items)==6
            for k,(budget,color) in enumerate(zip([15,250,2000],['#24749e','#3f8b79','#b07736'])):
                means=100*np.array([x['difference'][k] for x in items]); intervals=100*np.array([x['family95_intervals'][k] for x in items])
                ax.errorbar(means,np.arange(6)+(k-1)*.17,xerr=np.stack([means-intervals[:,0],intervals[:,1]-means]),fmt='o',capsize=3,color=color,label=f'B{budget:,}')
            ax.axvline(0,color='#48545c',linewidth=1); ax.set(yticks=np.arange(6),yticklabels=labels,ylim=(5.5,-.5),xlabel='Change in recovery (percentage points)',title=f'{d}D · {panel} source truth');p.style(ax)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.62,.95),ncol=3,frameon=False)
    fig.suptitle('MONET: all level-policy comparisons and retention budgets',y=.99,fontsize=15)
    fig.subplots_adjust(left=.28,right=.98,top=.84,bottom=.18,wspace=.20,hspace=.40)
    fig.text(.08,.035,'100,000 paired resamples of 16 regions; intervals adjusted over all 72 metrics. Broad differences from coarse200 are zero by construction.\nA primary lead requires source routing to pass both panels against both 300N controls; a win over coarse200 alone is insufficient.\nEvery comparison also requires tight gain, broader/cohort retention and regional consistency. Exposed development; no production promotion.',fontsize=9,color='#48545c');p.save(fig,'monet-level-policy-effects')
    fig,axes=plt.subplots(1,2,figsize=(12.4,6.4),sharey=True)
    costs={}
    for ax,d in zip(axes,[2,3]):
        regions=[r for r in summary['regions'] if r['dimension']==d];assert len(regions)==16
        for j,(key,color,label) in enumerate([('rms','#24749e','RMS movement'),('p95','#b07736','95th percentile movement')]):
            for child in range(4):
                yy=[r['transition'][child]['normalized_displacement'][key] for r in regions]
                ax.scatter(np.arange(16)+(child-1.5)*.15+(j-.5)*.025,yy,s=15,marker='o' if j==0 else 's',color=color,alpha=.75,label=label if child==0 else None)
        ax.set(xticks=[0,4,8,12,15],xlabel='Fixed region index',title=f'{d}D · four child views per region');p.style(ax)
        costs[str(d)]={key:sum(r[key] for r in regions) for key in ['rows','child_rows_including_overlap','coordinate_payload_bytes','identity_payload_bytes','hierarchy_row_epochs','flat_row_epochs','budget_slack_row_epochs']}
    axes[0].set_ylabel('Displacement / coarse-map RMS radius'); handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.92),ncol=2,frameon=False)
    fig.suptitle('MONET: training-only alignment between zoom levels',y=.99,fontsize=15)
    fig.subplots_adjust(left=.095,right=.98,top=.78,bottom=.27,wspace=.15)
    fig.text(.095,.045,'Uniform similarity aligns each existing child to its shared coarse200 training rows; queries and quality do not fit the transform.\nThese are transition diagnostics with no acceptance gate. Retrieval remains in the original raw child frame.\nStorage keeps coarse N plus overlapping fine rows (~1.4N), coordinates and IDs. Using both levels requires one coarse and one fine\nquery placement; per-view work can be deferred. This does not qualify a seamless browser transition or a full-corpus hierarchy.',fontsize=9,color='#48545c');p.save(fig,'monet-level-policy-transitions')
    write(OUT/'figure-data.json',{'means':summary['means'],'comparisons':summary['comparisons'],'primary_dimension_lead':summary['primary_dimension_lead'],'costs':costs,'transition':[{'dimension':r['dimension'],'window':r['window'],'transition':r['transition']} for r in summary['regions']]})
    write(OUT/'input-bindings.json',p.BINDINGS)
    write(OUT/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'study_summary_sha256':sha(STUDY/'summary.json'),'audit_summary_sha256':sha(H/'monet-level-policy-audit-v1/summary.json'),'input_bindings_sha256':sha(OUT/'input-bindings.json'),'figure_data_sha256':sha(OUT/'figure-data.json'),'files':{f.name:sha(f) for f in OUT.iterdir() if f.suffix in ['.png','.svg']},'visual_review_pending':True,'scope':'Three report figures from the complete audited fixed-level family; no fitted-quality selection.'})

if __name__=='__main__':
    with threadpool_limits(limits=2):run()
