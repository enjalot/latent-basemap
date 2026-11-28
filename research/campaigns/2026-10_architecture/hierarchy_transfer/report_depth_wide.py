"""Every wide-depth contrast, view loss and discrete transition, without selection."""
import csv
import os
from pathlib import Path
import time
import numpy as np
from common import H, guard, read, write, sha, now
from audit_final_fresh_campaign import Audit
from depth_wide_math import PREFIX, BUDGETS, PAIRS, bytes_guard

NAMES={'monet-clip512':'MONET CLIP','monet-dino1536':'MONET DINO','openalex':'OpenAlex','jina-fineweb':'Jina Fineweb'}
LABELS={'fine16':'16-region local','fine64_route_only':'64 routes / old fits','fine64_refit':'64-region refit',
        'policy16':'16 + parent','policy64':'64 + parent','policy_three':'64 + 16 + parent',
        'flat413':'Flat413','flat563':'Flat563'}


def rows(path):
    with path.open() as stream:return list(csv.DictReader(stream))


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);a=Audit()
    root,summary,_=a.stage(PREFIX+'audit-v1');data=rows(root/'all-contrasts.csv')
    intent=read(H/(PREFIX+'intent-v1.json'));a.bind(H/(PREFIX+'intent-v1.json'))
    assert len(data)==320
    cases=[(n,d) for n in intent['panels'] for d in intent['dimensions']]
    figures={};displayed=[]
    def save(fig,stem):
        for extension in ['png','svg']:
            p=out/(stem+'.'+extension);fig.savefig(p,dpi=150);figures[p.name]=sha(p)
        plt.close(fig)
    for panel,pairs in [('mechanism',PAIRS[:3]),('policy',PAIRS[3:])]:
        guard();fig,axes=plt.subplots(len(pairs),len(BUDGETS),figsize=(23,len(pairs)*2.7),squeeze=False)
        for i,(candidate,control) in enumerate(pairs):
            for j,budget in enumerate(BUDGETS):
                ax=axes[i,j];selected=[r for r in data if r['candidate']==candidate and r['control']==control and int(r['budget'])==budget]
                lookup={(r['representation'],int(r['dimension'])):r for r in selected};assert set(lookup)==set(cases)
                for y,case in enumerate(cases):
                    row=lookup[case];lo,hi=float(row['CI_low_pp']),float(row['CI_high_pp'])
                    colour='#176b61' if lo>0 else '#ad4c3c' if hi<0 else '#747d89'
                    ax.plot([lo,hi],[y,y],color=colour,lw=1.1);ax.scatter([float(row['delta_pp'])],[y],s=12,color=colour);displayed.append(row)
                ax.axvline(0,color='#333',lw=.6);ax.set_ylim(len(cases)-.5,-.5)
                ax.set_yticks(range(len(cases)),[NAMES[n]+f' {d}D' for n,d in cases] if j==0 else [],fontsize=7)
                ax.set_title(f'{LABELS[candidate]} − {LABELS[control]}\nB{budget:,}',fontsize=8)
                ax.set_xlabel('Recall difference, pp',fontsize=7);ax.tick_params(axis='x',labelsize=7);ax.grid(axis='x',alpha=.15)
        fig.suptitle('Nested 16 → 64 regions | 1,048,576 references | exposed development queries\n'
                     'Original 40-contrast family intervals per case; colour is relative to zero, not recipe acceptance\n'
                     'Two-level local work matches Flat413; three-level total row-epochs match Flat563. Fit counts and placement passes differ.',fontsize=10)
        fig.tight_layout(rect=[0,0,1,.95]);save(fig,'depth-wide-'+panel)
    assert len(displayed)==320 and sorted((r['representation'],r['dimension'],r['candidate'],r['control'],r['budget']) for r in displayed)==sorted((r['representation'],r['dimension'],r['candidate'],r['control'],r['budget']) for r in data)
    components=rows(root/'view-loss-components.csv');arms=['fine16','fine64_route_only','fine64_refit']
    fig,axes=plt.subplots(1,len(BUDGETS),figsize=(23,10),squeeze=False)
    for j,budget in enumerate(BUDGETS):
        ax=axes[0,j];labels=[];ys=[];values=[]
        for i,(name,dimension) in enumerate(cases):
            for z,arm in enumerate(arms):
                row=next(r for r in components if r['representation']==name and int(r['dimension'])==dimension and r['arm']==arm and int(r['budget'])==budget)
                ys.append(4*i+z);labels.append(f'{NAMES[name]} {dimension}D | {LABELS[arm]}')
                value=[float(row[k]) for k in ['recall_percent','inside_view_miss_percent','outside_view_loss_percent']]
                assert abs(sum(value)-100)<1e-10;values.append(value)
        values=np.asarray(values);left=np.zeros(len(values))
        for z,(label,colour) in enumerate([('Recovered','#5a9e87'),('Miss inside view','#dfba73'),('Outside view','#ce8275')]):
            ax.barh(ys,values[:,z],left=left,height=.8,color=colour,label=label);left+=values[:,z]
        ax.invert_yaxis();ax.set_yticks(ys,labels if j==0 else [],fontsize=7);ax.set_xlim(0,100);ax.set_title(f'B{budget:,}',fontsize=9)
        ax.set_xlabel('Source15 neighbor mass, %',fontsize=8)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.61,.95))
    fig.suptitle('Where source neighbors are lost | all eight cases and three local views\n'
                 'Descriptive global-denominator means. Route restriction loses coverage; refitting cannot recover neighbors excluded by that route.',fontsize=11)
    fig.tight_layout(rect=[0,0,1,.91]);save(fig,'depth-wide-view-losses')
    transitions=rows(root/'all-transitions.csv');policies=['policy16','policy64','policy_three']
    fig,axes=plt.subplots(1,3,figsize=(15,6),squeeze=False)
    for z,policy in enumerate(policies):
        ax=axes[0,z];values=np.zeros((8,len(BUDGETS)-1))
        for i,(name,dimension) in enumerate(cases):
            for j,budget in enumerate(BUDGETS[:-1]):
                row=next(r for r in transitions if r['representation']==name and int(r['dimension'])==dimension and r['policy']==policy and int(r['from_budget'])==budget)
                values[i,j]=100*float(row['query_loss_fraction'])
                ax.text(j,i,f"{values[i,j]:.2f}%\n{float(row['delta_pp']):+.2f} pp",ha='center',va='center',fontsize=8)
        ax.imshow(values,cmap='YlOrRd',vmin=0,vmax=max(5.,max(float(r['query_loss_fraction'])*100 for r in transitions)),aspect='auto')
        ax.set_yticks(range(8),[f'{NAMES[n]} {d}D' for n,d in cases] if z==0 else [],fontsize=8)
        ax.set_xticks(range(len(BUDGETS)-1),[f'{x:,} → {y:,}' for x,y in zip(BUDGETS[:-1],BUDGETS[1:])],fontsize=8);ax.set_title(LABELS[policy],fontsize=10)
    fig.suptitle('Discrete budget transitions | cell = fraction of queries losing recall, then mean recall change\n'
                 'Descriptive values on exposed queries; these transitions do not establish continuous camera-zoom behavior.',fontsize=11)
    fig.tight_layout(rect=[0,0,1,.90]);save(fig,'depth-wide-transitions')
    write(out/'figure-source-rows.json',displayed);write(out/'bindings.json',a.bindings)
    write(out/'summary.json',dict(status='complete',utc=now(),seconds=time.monotonic()-tick,original_contrasts=320,view_loss_rows=len(components),transition_rows=len(transitions),figures=figures,
        files={'figure-source-rows.json':sha(out/'figure-source-rows.json')},bindings_sha256=sha(out/'bindings.json'),verified_bindings=len(a.bindings),
        all_frozen_candidates_displayed=True,new_inference_or_selection=False,artifact_bytes=bytes_guard(),scope='Complete exploratory figures with original case-family intervals, global-denominator source mass and discrete transitions. No fresh confirmation or production promotion; visual review still required.'))


if __name__=='__main__':run()
