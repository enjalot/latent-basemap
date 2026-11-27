"""Show every paired response difference alongside each original model effect."""
import csv
import os
from pathlib import Path
import time
import numpy as np
from common import H, guard, read, write, sha, now
from paired_response import PREFIX, PAIRS, TREATMENTS, BUDGETS, Inputs, checked_stage, bytes_guard


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);a=Inputs();root,summary=checked_stage(a,PREFIX+'audit-v1')
    a.bind(root/'bindings.json',summary['bindings_sha256'])
    for p,digest in read(root/'bindings.json').items():a.bind(p,digest)
    for f,digest in summary['files'].items():a.bind(root/f,digest)
    with (root/'all-interactions.csv').open() as stream:data=list(csv.DictReader(stream))
    assert len(data)==128
    names={'monet-clip512':'CLIP','monet-dino1536':'DINO','jina-fineweb-paired':'Jina','qwen-fineweb-paired':'Qwen'}
    figures={};displayed=[]
    def save(fig,stem):
        for ext in ['png','svg']:
            p=out/(stem+'.'+ext);fig.savefig(p,dpi=150);figures[p.name]=sha(p)
        plt.close(fig)
    for first,second in PAIRS:
        guard();pair=[r for r in data if r['first']==first and r['second']==second];assert len(pair)==64
        lookup={(r['intervention'],int(r['dimension']),int(r['budget'])):r for r in pair}
        fig,axes=plt.subplots(8,4,figsize=(19,15),squeeze=False)
        for i,treatment in enumerate(TREATMENTS):
            for j,budget in enumerate(BUDGETS):
                ax=axes[i,j]
                for y,d in enumerate([2,3]):
                    r=lookup[(treatment[0],d,budget)];lo,hi=float(r['CI_low_pp']),float(r['CI_high_pp'])
                    colour='#176b61' if lo>0 else '#ad4c3c' if hi<0 else '#747d89'
                    ax.plot([lo,hi],[y,y],color=colour,lw=1.3);ax.scatter(float(r['interaction_pp']),y,color=colour,s=16);displayed.append(r)
                ax.axvline(0,color='#333',lw=.6);ax.set_ylim(1.6,-.6);ax.set_yticks([0,1],['2D','3D'] if j==0 else [])
                ax.set_title(treatment[1]+f' | B{budget:,}',fontsize=8)
                ax.tick_params(axis='x',labelsize=7);ax.grid(axis='x',alpha=.15)
                if i==7:ax.set_xlabel(f'{names[second]} response − {names[first]} response, pp',fontsize=8)
        fig.suptitle(f'Matched identities: {names[first]} → {names[second]} | all eight intervention responses\n'
                     'Response = candidate recall minus its own model control; interaction = second response minus first response\n'
                     '32-contrast conditional intervals per pair/dimension. Exposed-query analysis after earlier individual-study results.',fontsize=11)
        foot=('Positive can mean a smaller loss, not a useful intervention. Original model effects are shown in the companion figure and CSV.\n'
              '2,048 matched query families;262,144 common reference identities. Each representation defines its own source15-neighbor task.\n'
              'Interventions have different support, work and map scopes; this is not a ranking or an isolated architecture/semantic-quality effect.')
        fig.text(.015,.012,foot,fontsize=9,va='bottom');fig.tight_layout(rect=[0,.07,1,.94]);save(fig,first+'-paired-interactions')
        fig,axes=plt.subplots(1,4,figsize=(19,12),squeeze=False)
        for j,budget in enumerate(BUDGETS):
            ax=axes[0,j];values=np.zeros((16,1));labels=[]
            for i,treatment in enumerate(TREATMENTS):
                for z,d in enumerate([2,3]):
                    y=2*i+z;r=lookup[(treatment[0],d,budget)];value=float(r['interaction_pp']);values[y,0]=value
                    mark='*' if float(r['CI_low_pp'])>0 or float(r['CI_high_pp'])<0 else ''
                    ax.text(0,y,f"{names[first]} {float(r['first_effect_pp']):+.2f} | {names[second]} {float(r['second_effect_pp']):+.2f}\nΔ {value:+.2f}{mark}",ha='center',va='center',fontsize=8,color='#111')
                    labels.append(treatment[1]+f' / {d}D')
            ax.imshow(values,cmap='RdBu',vmin=-10,vmax=10,alpha=.28,aspect='auto');ax.set_xticks([])
            ax.set_yticks(range(16),labels if j==0 else [],fontsize=8);ax.set_title(f'B{budget:,}',fontsize=10)
            for y in np.arange(1.5,16,2):ax.axhline(y,color='white',lw=2)
        fig.suptitle(f'Original candidate-minus-control effects | {names[first]} and {names[second]} on matched identities\n'
                     'Each cell shows first effect, second effect, then their difference, in percentage points.\n'
                     '* marks an interaction interval excluding zero; individual effects are descriptive means here.',fontsize=11)
        fig.text(.015,.012,foot,fontsize=9,va='bottom');fig.tight_layout(rect=[0,.08,1,.92]);save(fig,first+'-original-effects')
    assert len(displayed)==128
    ids=lambda rows:sorted((r['first'],r['second'],r['dimension'],r['intervention'],r['budget']) for r in rows)
    assert ids(displayed)==ids(data)
    write(out/'figure-source-rows.json',displayed);write(out/'bindings.json',a.bindings)
    write(out/'summary.json',dict(status='complete',utc=now(),seconds=time.monotonic()-tick,original_interactions=128,
        model_effect_means_displayed=256,figures=figures,files={'figure-source-rows.json':sha(out/'figure-source-rows.json')},
        verified_bindings=len(a.bindings),bindings_sha256=sha(out/'bindings.json'),artifact_bytes=bytes_guard(),
        scope='All specified paired-model interactions and both original effects. No new inference, selection or fresh confirmation. Visual review required.'))


if __name__=='__main__':run()
