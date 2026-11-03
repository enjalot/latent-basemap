"""Render the fixed six-candidate family only after its complete numerical audit."""
import hashlib
import json
from pathlib import Path
from datetime import datetime,timezone
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S=C/'refined-mode-affine-blend-v1'
OUT=S/'figures-v1'


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def run():
    summary=read(S/'summary.json');audit=read(S/'result-audit.json')
    assert summary['status']=='complete' and audit['status']=='passed'
    assert audit['summary_sha256']==sha(S/'summary.json')
    assert read(S/'resource-complete.json')['worker_exited']
    assert not OUT.exists()
    data={'utc':datetime.now(timezone.utc).isoformat(),'summary_sha256':sha(S/'summary.json'),
          'audit_sha256':sha(S/'result-audit.json'),'comparisons':summary['comparisons'],
          'metrics':summary['metrics'],'family_size':108,'bootstrap_draws':100000}
    OUT.mkdir()
    (OUT/'plot-data.json').write_text(json.dumps(data,indent=2)+'\n')
    fig,axes=plt.subplots(2,4,figsize=(13.2,6.4))
    for row,d in enumerate([2,3]):
        cases=[r for r in summary['comparisons'] if r['dimension']==d]
        for column,j in enumerate([0,4,2,7]):
            ax=axes[row,column]
            xs=np.array([r['alpha'] for r in cases])*100
            means=np.array([r['controls']['support4M']['difference'][j] for r in cases])*100
            ci=np.array([r['controls']['support4M']['family95_intervals'][j] for r in cases])*100
            ax.errorbar(xs,means,yerr=np.stack([means-ci[:,0],ci[:,1]-means]),fmt='o-',
                        capsize=4,color='#287889' if d==2 else '#a45b2b')
            ax.axhline(0,color='#888',linewidth=.8)
            threshold=.5 if j in [0,4] else -.5
            ax.axhline(threshold,color='#356b47',linestyle='--',linewidth=1)
            ax.set_xticks([5,10,20]);ax.set_xlabel('Mode blend weight (%)')
            ax.set_ylabel(f'{d}D change (percentage points)')
            ax.grid(alpha=.15)
            if row==0:ax.set_title(['250K panel: tight B15','2M panel: tight B15',
                                   '250K panel: wide B2000','2M panel: wide B16000'][column])
    passed=sum(r['passes_both_controls_and_geometry'] for r in summary['comparisons'])
    fig.suptitle(f'Affine/mode blending: {passed} of 6 candidates pass the complete screen',y=.99)
    fig.text(.5,.055,'Changes relative to retained 4M-support affine maps; bars are simultaneous family95 intervals.',
             ha='center',fontsize=9)
    fig.text(.5,.025,'Dashed: +0.5pp required tight gain / -0.5pp allowed wide loss. Other metrics and cohorts also enter the screen.',
             ha='center',fontsize=9)
    fig.text(.5,.003,'Six preset blends · 108 contrasts · 100,000 paired draws · Reused development queries',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.09,1,.95))
    for ext in ['png','svg']:fig.savefig(OUT/f'comparison.{ext}',dpi=160)
    plt.close(fig)
    shutil.copy2(__file__,OUT/'render.py')
    (OUT/'render-receipt.json').write_text(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),
        'plot_data_sha256':sha(OUT/'plot-data.json'),'PNG_sha256':sha(OUT/'comparison.png'),
        'SVG_sha256':sha(OUT/'comparison.svg'),'source_sha256':sha(OUT/'render.py'),
        'scores_changed':False,'visual_review_pending':True},indent=2)+'\n')


if __name__=='__main__':run()
