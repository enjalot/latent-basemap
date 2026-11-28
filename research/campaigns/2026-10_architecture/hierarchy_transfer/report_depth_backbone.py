"""Every stronger-backbone contrast, coverage loss and discrete transition."""
import argparse
import os
from pathlib import Path
import time
import numpy as np
from common import H, read, write, sha, now
from audit_final_fresh_campaign import Audit
from depth_backbone_math import PREFIX, PANELS, PAIRS, MAIN_BUDGETS, WIDE_BUDGETS, bytes_guard
from depth_backbone_math import compact_write as write
from report_depth_resolution import rows, NAMES

LABELS={'new_fine64':'413-parent local64','old_fine64':'263-parent local64',
        'new_policy':'New two-level policy','old_policy64':'Previous two-level policy',
        'flat413':'Flat413','flat563':'Flat563','parent_restricted64':'413 coordinates / 64 routing',
        'retained_incumbent':'Retained OpenAlex'}


def run(population,reuse_report=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);a=Audit()
    root,summary,_=a.stage(PREFIX+population+'-audit-v2');data=rows(root/'all-contrasts.csv')
    previous=None;previous_summary=None;reuse_provenance=None
    if reuse_report is not None:
        assert population=='retained' and reuse_report=='depth-backbone-retained-report-v2'
        previous,previous_summary,_=Audit().stage(reuse_report)
        assert previous_summary['population']==population
        reuse_provenance=dict(path=str(previous),summary_sha256=sha(previous/'summary.json'),
                             terminal_sha256=sha(previous/'terminal.json'),
                             change='Clarify that the retained coverage figure displays only the new local arm. Numeric evidence and other figures unchanged.')
    budgets=WIDE_BUDGETS if population=='wide' else MAIN_BUDGETS
    panels=['openalex'] if population=='retained' else PANELS;cases=[(n,d) for n in panels for d in [2,3]]
    groups=[('retained',[('new_policy',c) for c in ['retained_incumbent','old_policy64','flat563']])] if population=='retained' else [
        ('mechanism',[PAIRS[i] for i in [0,4,5]]),('policy',[PAIRS[i] for i in [1,2,3]])]
    nref={'main':262144,'wide':1048576,'retained':217782}[population];figures={};displayed=[]
    def save(fig,stem):
        for extension in ['png','svg']:
            path=out/(stem+'.'+extension)
            if previous is not None and not stem.endswith('-coverage'):
                os.link(previous/path.name,path)
                assert sha(path)==previous_summary['figures'][path.name]
            else:fig.savefig(path,dpi=145)
            figures[path.name]=sha(path)
        plt.close(fig)
    for title,pairs in groups:
        fig,axes=plt.subplots(len(pairs),len(budgets),figsize=(4.2*len(budgets),2.9*len(pairs)+1.1),squeeze=False)
        for i,(candidate,control) in enumerate(pairs):
            for j,budget in enumerate(budgets):
                ax=axes[i,j]
                chosen=[r for r in data if r['candidate']==candidate and r['control']==control and int(r['budget'])==budget]
                lookup={(r['representation'],int(r['dimension'])):r for r in chosen};assert set(lookup)==set(cases)
                for y,case in enumerate(cases):
                    row=lookup[case];lo,hi=float(row['CI_low_pp']),float(row['CI_high_pp'])
                    colour='#176b61' if lo>0 else '#ad4c3c' if hi<0 else '#747d89'
                    ax.plot([lo,hi],[y,y],color=colour,lw=1.2);ax.scatter([float(row['delta_pp'])],[y],s=15,color=colour);displayed.append(row)
                ax.axvline(0,color='#333',lw=.6);ax.set_ylim(len(cases)-.5,-.5)
                ax.set_yticks(range(len(cases)),[NAMES[n]+f' {d}D' for n,d in cases] if j==0 else [],fontsize=7)
                ax.set_title(f'{LABELS[candidate]} − {LABELS[control]}\nB{budget:,}',fontsize=8)
                ax.set_xlabel('Recall difference, pp',fontsize=8);ax.tick_params(axis='x',labelsize=7);ax.grid(axis='x',alpha=.15)
        family=12 if population=='retained' else 6*len(budgets)
        fig.suptitle(f'Stronger backbone | {nref:,} references | exposed development queries\n'
                     f'Original {family}-contrast case-family intervals. Parent, partitions, routes and initialization change jointly.\n'
                     'New policy versus Flat563: 563N row-epochs each; 65 versus 1 fits and 2 versus 1 placements. Retained historical work unknown.',fontsize=10)
        fig.tight_layout(rect=[0,0,1,.88]);save(fig,'depth-backbone-'+population+'-'+title)
    identity=lambda r:(r['representation'],r['dimension'],r['candidate'],r['control'],r['budget'])
    assert len(displayed)==len(data)==summary['contrasts'] and sorted(map(identity,displayed))==sorted(map(identity,data))
    losses=rows(root/'view-loss-components.csv');arms=['new_fine64'] if population=='retained' else ['new_fine64','parent_restricted64']
    fig,axes=plt.subplots(len(arms),len(budgets),figsize=(4.2*len(budgets),3.4*len(arms)+1.2),squeeze=False)
    for i,arm in enumerate(arms):
        for j,budget in enumerate(budgets):
            ax=axes[i,j]
            for y,(name,dimension) in enumerate(cases):
                row=next(r for r in losses if r['arm']==arm and int(r['budget'])==budget and r['representation']==name and int(r['dimension'])==dimension)
                values=[float(row[k]) for k in ['recall_percent','inside_view_miss_percent','outside_view_loss_percent']];assert abs(sum(values)-100)<1e-10
                offset=0
                for value,colour,label in zip(values,['#176b61','#ddbe7f','#b65c50'],['Recovered','Inside view but missed','Outside view']):
                    ax.barh(y,value,left=offset,height=.6,color=colour,label=label if y==0 else None);offset+=value
            ax.set_xlim(0,100);ax.set_ylim(len(cases)-.5,-.5);ax.set_yticks(range(len(cases)),[NAMES[n]+f' {d}D' for n,d in cases] if j==0 else [],fontsize=7)
            ax.set_title(LABELS[arm]+f' | B{budget:,}',fontsize=8);ax.set_xlabel('Global source15 mass, %',fontsize=8)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.55,.91),fontsize=9)
    detail=('New local coordinates use the 413-parent, 64-region routes.' if population=='retained' else
            'Both coordinate choices use the same 413-parent, 64-region routes.')
    fig.suptitle('Eligibility versus ranking losses | original global15 denominator\n'
                 +detail+' Algebraic description, not a causal optimizer decomposition.',fontsize=11)
    fig.tight_layout(rect=[0,0,1,.82 if len(arms)>1 else .70]);save(fig,'depth-backbone-'+population+'-coverage')
    transition_rows=rows(root/'all-transitions.csv');fig,axes=plt.subplots(1,2,figsize=(13,6 if len(cases)>2 else 4),squeeze=False)
    ceiling=max(5.,max(100*float(r['query_loss_fraction']) for r in transition_rows))
    for j,policy in enumerate(['new_policy','old_policy64']):
        ax=axes[0,j];values=np.zeros((len(cases),len(budgets)-1))
        for i,(name,dimension) in enumerate(cases):
            for b,budget in enumerate(budgets[:-1]):
                row=next(r for r in transition_rows if r['policy']==policy and r['representation']==name and int(r['dimension'])==dimension and int(r['from_budget'])==budget)
                values[i,b]=100*float(row['query_loss_fraction'])
                ax.text(b,i,f"{values[i,b]:.2f}%\n{float(row['delta_pp']):+.2f} pp",ha='center',va='center',fontsize=8)
        ax.imshow(values,cmap='YlOrRd',vmin=0,vmax=ceiling,aspect='auto')
        ax.set_yticks(range(len(cases)),[NAMES[n]+f' {d}D' for n,d in cases] if j==0 else [],fontsize=8)
        ax.set_xticks(range(len(budgets)-1),[f'{x:,} → {y:,}' for x,y in zip(budgets[:-1],budgets[1:])],fontsize=7);ax.set_title(LABELS[policy])
    fig.suptitle('Discrete policy transitions | fraction losing recall, then mean change\n'
                 'Broad equality to the chosen parent is by construction; no continuous-zoom guarantee.',fontsize=11)
    fig.tight_layout(rect=[0,0,1,.87]);save(fig,'depth-backbone-'+population+'-transitions')
    if previous is not None:
        assert read(previous/'figure-source-rows.json')==displayed
        assert read(previous/'bindings.json')==a.bindings
        for name in ['figure-source-rows.json','bindings.json']:os.link(previous/name,out/name)
    else:
        write(out/'figure-source-rows.json',displayed);write(out/'bindings.json',a.bindings)
    write(out/'summary.json',dict(status='complete',utc=now(),seconds=time.monotonic()-tick,population=population,
                                  original_contrasts=len(data),coverage_rows=len(losses),transition_rows=len(transition_rows),figures=figures,
                                  files={'figure-source-rows.json':sha(out/'figure-source-rows.json')},bindings_sha256=sha(out/'bindings.json'),
                                  verified_bindings=len(a.bindings),artifact_bytes=bytes_guard(),all_frozen_candidates_displayed=True,new_selection=False,
                                  reused_report=reuse_provenance,
                                  scope='Complete original comparison families, coverage components and transitions. Visual review still required.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--population',choices=['main','wide','retained'],required=True)
    p.add_argument('--reuse-report');args=p.parse_args();run(args.population,args.reuse_report)
