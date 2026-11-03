"""Display every audited fresh contrast and decision guard with original scopes."""
from collections import defaultdict
import csv
import os
from pathlib import Path
import time

import numpy as np
from common import H, read, write, sha, now, guard
from audit_final_fresh_campaign import Audit

NAMES={'monet-clip512':'MONET CLIP','monet-dino1536':'MONET DINO','openalex':'OpenAlex',
       'jina-fineweb':'Jina Fineweb','jina-pile':'Jina Pile','minilm-wikipedia':'MiniLM Wiki',
       'jina-fineweb-paired':'Jina paired','qwen-fineweb-paired':'Qwen paired'}
LABELS={'backbone_fine15':'Hierarchy at B15','backbone_blend_local50':'Half static blend',
        'million200':'1M support / 200','large800':'262K support / 800',
        'large_flat263long':'Flat263','large_flat413long':'Flat413','retained_incumbent':'Retained OpenAlex'}
PAIRS=[('backbone_fine15','large_flat263long'),('backbone_fine15','large_flat413long'),
       ('backbone_blend_local50','large_flat263long'),('backbone_blend_local50','large_flat413long'),
       ('million200','large800')]


def csv_rows(path):
    with path.open() as stream:return list(csv.DictReader(stream))


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);a=Audit()
    root,summary,_=a.stage('final-fresh-closure-audit-v3')
    rows=csv_rows(root/'all-frozen-contrasts.csv');decisions=csv_rows(root/'all-frozen-decisions.csv')
    checks=csv_rows(root/'all-decision-checks.csv')
    assert len(rows)==536 and len(decisions)==76
    figures={};displayed=[];decision_cells=[]
    panels=[('main',2),('main',3),('wide',2),('wide',3),('retained',None)]
    for kind,dimension in panels:
        guard();selected=[r for r in rows if r['block']==kind and (dimension is None or r['case'].endswith(f'-{dimension}d'))]
        budgets=sorted({int(r['budget']) for r in selected})
        pairs=PAIRS if kind!='retained' else [(label,'retained_incumbent') for label in
            ['large_flat263long','large_flat413long','large800','backbone_fine15','backbone_blend_local50','million200']]
        cases=sorted({r['case'] for r in selected})
        height=len(pairs)*(1.1+.22*len(cases))
        fig,axes=plt.subplots(len(pairs),len(budgets),figsize=(4.3*len(budgets),height),squeeze=False)
        for i,(candidate,control) in enumerate(pairs):
            for j,budget in enumerate(budgets):
                ax=axes[i,j];values=[r for r in selected if r['candidate']==candidate and r['control']==control and int(r['budget'])==budget]
                lookup={r['case']:r for r in values};assert len(lookup)==len(values)
                for y,case in enumerate(cases):
                    if case not in lookup:
                        ax.text(.04,y,'not nominated',transform=ax.get_yaxis_transform(),fontsize=6,color='#737b88',va='center');continue
                    r=lookup[case];lo,hi=float(r['ci_low_pp']),float(r['ci_high_pp']);margin=float(r['minimum_delta_pp'])
                    color='#176b61' if lo>=margin else '#ae4b3c' if hi<margin else '#a27420'
                    ax.plot([lo,hi],[y,y],color=color,lw=1.15);ax.scatter([float(r['delta_pp'])],[y],s=12,color=color)
                    displayed.append(r)
                ax.axvline(0,color='#333',lw=.6)
                ax.axvline(.5 if budget==15 else -.5,color='#a27420',lw=.65,ls='--')
                ax.set_ylim(len(cases)-.5,-.5)
                labels=[f"{NAMES[c.rsplit('-',1)[0]]} {c.rsplit('-',1)[1].upper()}" for c in cases]
                ax.set_yticks(range(len(cases)),labels if j==0 else [],fontsize=7)
                ax.set_title(f'{LABELS[candidate]} − {LABELS[control]}\nB{budget:,}',fontsize=8)
                ax.set_xlabel('Recall difference, pp',fontsize=7);ax.tick_params(axis='x',labelsize=7);ax.grid(axis='x',alpha=.15)
        references={'main':262144,'wide':1048576,'retained':217782}[kind]
        suffix=f'{dimension}D' if dimension else '2D and 3D'
        protocol='Retained 2D uses the recorded exact-local-source amendment; 3D global source is unchanged.' if kind=='retained' else 'Original frozen source protocol; separate fixed-fit/reference case families.'
        fig.suptitle(f'Fresh query families | {references:,} references | {suffix}\n'
                     'Original adjusted intervals; colour = interval versus frozen margin, not complete recipe acceptance\n'+protocol,fontsize=10)
        fig.tight_layout(rect=[0,0,1,.965])
        stem=f'fresh-contrasts-{kind}'+(f'-{dimension}d' if dimension else '')
        for extension in ['png','svg']:
            path=out/(stem+'.'+extension);fig.savefig(path,dpi=150);figures[path.name]=sha(path)
        plt.close(fig)
    assert len(displayed)==536
    def row_key(row):return tuple(row[k] for k in ['block','case','candidate','control','budget'])
    assert sorted(row_key(r) for r in displayed)==sorted(row_key(r) for r in rows)
    indexed=defaultdict(list)
    for check in checks:indexed[(check['block'],check['case'],check['candidate'])].append(check)
    kinds=['conditional_interval','cohort_axis','descriptive_cohort_retention','query_loss_fraction',
           'transition_loss_fraction','transition_mean_delta','lifecycle_cost']
    state_codes={'meets':0,'unresolved_interval':1,'unassessable':2,'does_not_meet':3}
    labels=['Interval\nmargins','Eligible\ncohort axes','Eligible\ncohort means','Query-loss\nfraction','Transition\nloss fraction','Transition\nmean','Resource\nceilings','Overall\ndecision']
    palette=ListedColormap(['#d9eee4','#f3e3bd','#e5e8ec','#efd0ca'])
    for kind in ['main','wide','retained']:
        chosen=sorted([r for r in decisions if r['block']==kind],key=lambda r:(r['candidate'],r['case']))
        values=np.empty((len(chosen),len(kinds)+1),int);notes=[]
        for i,row in enumerate(chosen):
            available=indexed[(kind,row['case'],row['candidate'])]
            for j,check_kind in enumerate(kinds):
                cells=[c for c in available if c['kind']==check_kind];assert cells
                values[i,j]=max(state_codes[c['state']] for c in cells)
            values[i,-1]={'meets_assessed_frozen_requirements':0,'not_established':1,'does_not_meet_frozen_requirements':3}[row['status']]
            label=LABELS[row['candidate']]+' | '+NAMES[row['case'].rsplit('-',1)[0]]+' '+row['case'].rsplit('-',1)[1].upper()
            notes.append(label+f" | small cohorts: {row['cohort_scope_gaps']}")
            decision_cells.append(dict(block=kind,case=row['case'],candidate=row['candidate'],states=values[i].tolist(),small_cohort_gaps=int(row['cohort_scope_gaps'])))
        fig,ax=plt.subplots(figsize=(13.5,max(5,.26*len(chosen)+2.5)))
        ax.imshow(values,aspect='auto',cmap=palette,vmin=0,vmax=3)
        for i in range(len(chosen)):
            for j in range(len(kinds)+1):ax.text(j,i,['meets','unresolved','unknown','fails'][values[i,j]],ha='center',va='center',fontsize=7)
        ax.set_yticks(range(len(chosen)),notes,fontsize=7);ax.set_xticks(range(len(kinds)+1),labels,fontsize=8)
        ax.xaxis.tick_top();ax.tick_params(length=0)
        ax.set_title(f'{kind.upper()} | Every specified candidate and frozen guard\n'
                     'Small cohorts have fewer than 40 queries and remain unassessed; colours do not remove those scope gaps.',fontsize=10,pad=42)
        fig.tight_layout()
        for extension in ['png','svg']:
            path=out/f'fresh-decision-guards-{kind}.{extension}';fig.savefig(path,dpi=150);figures[path.name]=sha(path)
        plt.close(fig)
    assert len(decision_cells)==76
    write(out/'original-figure-rows.json',displayed);write(out/'decision-matrix-cells.json',decision_cells)
    write(out/'bindings.json',a.bindings)
    write(out/'summary.json',dict(status='complete',utc=now(),seconds=time.monotonic()-tick,
        closure_summary_sha256=a.bind(root/'summary.json'),plotted_original_contrasts=536,plotted_candidate_decisions=76,
        figures=figures,files={p.name:sha(p) for p in [out/'original-figure-rows.json',out/'decision-matrix-cells.json']},
        verified_bindings=len(a.bindings),bindings_sha256=sha(out/'bindings.json'),
        source_precision_amendment_explicit=True,new_inference_or_recipe_selection=False,
        scope='Every original contrast and candidate decision is shown. Colours encode frozen interval/guard conventions, not new tests or a utility ranking. Main/wide source protocols remain original; retained local source amendment is explicit. Visual inspection remains required.'))


if __name__=='__main__':run()
