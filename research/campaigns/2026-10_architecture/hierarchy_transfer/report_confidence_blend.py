"""Complete confidence-gating figures without choosing a recipe or new intervals."""
import csv
import os
from pathlib import Path
import time
import numpy as np
from common import H, read, write, sha, now, guard
from audit_validation_preparation import Audit


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);a=Audit()
    root,summary=a.stage('confidence-blend-audit-v1')
    a.bind(root/'bindings.json',summary['bindings_sha256'])
    for path,digest in read(root/'bindings.json').items():a.bind(path,digest)
    with (root/'all-contrasts.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==summary['contrasts']==624
    intent=read(H/'confidence-blend-intent-v1.json');a.bind(H/'confidence-blend-intent-v1.json')
    names={'monet-clip512':'MONET CLIP','monet-dino1536':'MONET DINO','openalex':'OpenAlex',
           'jina-fineweb':'Jina Fineweb','jina-pile':'Jina Pile','minilm-wikipedia':'MiniLM Wiki',
           'jina-fineweb-paired':'Jina paired','qwen-fineweb-paired':'Qwen paired'}
    arm_names={'confidence_gated':'Confidence gate','training_mean':'Training mean weight',
               'within_route_shuffled':'Within-route shuffle','local_fraction0.5':'Fixed half blend','flat413_long':'Flat413'}
    figures={};case_rows=[]
    for kind in ['main','wide']:
        guard();budgets=intent['budgets'][kind];pairs=intent['comparisons']
        cases=[(name,d) for name in intent[kind+'_panels'] for d in [2,3]]
        fig,axes=plt.subplots(len(pairs),len(budgets),figsize=(4.4*len(budgets),len(pairs)*(1.4+.20*len(cases))),squeeze=False)
        for i,(candidate,control) in enumerate(pairs):
            for j,budget in enumerate(budgets):
                ax=axes[i,j]
                selected=[r for r in rows if r['population']==kind and r['candidate']==candidate and r['control']==control and int(r['budget'])==budget]
                lookup={(r['representation'],int(r['dimension'])):r for r in selected}
                assert set(lookup)==set(cases)
                for y,case in enumerate(cases):
                    r=lookup[case];lo,hi=float(r['CI_low_pp']),float(r['CI_high_pp']);mean=float(r['delta_pp'])
                    color='#176b61' if lo>0 else '#ad4c3c' if hi<0 else '#6d7786'
                    ax.plot([lo,hi],[y,y],color=color,lw=1.1);ax.scatter([mean],[y],color=color,s=10)
                    case_rows.append(dict(r))
                ax.axvline(0,color='#333',lw=.65);ax.invert_yaxis()
                ax.set_yticks(range(len(cases)),[f'{names[n]} {d}D' for n,d in cases] if j==0 else [],fontsize=7)
                ax.set_title(f'{arm_names[candidate]} − {arm_names[control]}\nB{budget:,}',fontsize=8)
                ax.tick_params(axis='x',labelsize=7);ax.grid(axis='x',alpha=.16)
                ax.set_xlabel('Recall difference, pp',fontsize=7)
        refs=262144 if kind=='main' else 1048576
        fig.suptitle(f'Boundary-confidence attenuation | {refs:,} references | exposed development queries\n'
                     f'All {24 if kind=="main" else 30} comparisons per case retain their original family-adjusted intervals; no fresh confirmation',fontsize=11)
        fig.tight_layout(rect=[0,0,1,.975])
        for suffix in ['png','svg']:
            path=out/f'confidence-gate-{kind}.{suffix}';fig.savefig(path,dpi=150);figures[path.name]=sha(path)
        plt.close(fig)
    assert len(case_rows)==624
    write(out/'figure-source-rows.json',case_rows);write(out/'bindings.json',a.bindings)
    write(out/'summary.json',dict(status='complete',utc=now(),seconds=time.monotonic()-tick,original_contrasts=624,
        figures=figures,files={'figure-source-rows.json':sha(out/'figure-source-rows.json')},
        bindings_sha256=sha(out/'bindings.json'),verified_bindings=len(a.bindings),
        all_frozen_arms_and_controls_displayed=True,selection_or_new_inference=False,
        scope='Complete exploratory response curves. Positive, negative and crossing original intervals all remain visible. No ranked shortlist, fresh confirmation or campaign-wide coverage claim.'))


if __name__=='__main__':run()
