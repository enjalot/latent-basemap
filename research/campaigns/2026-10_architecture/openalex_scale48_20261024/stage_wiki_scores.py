"""Admit only existing original Wikipedia public roles for the4M comparison."""
from .common import *
from .stage_benchmarks import job


def run():
    ds='minilm-wikipedia-en';root=ROOT/'benchmarks'/ds/'4m'
    reg=read(ROOT/'registrations/wikipedia4m-partial-v1.json');mp=reg['role_manifest']
    admission=ROOT/'registrations/wikipedia4m-truth-admission-v1.json';entries=[]
    for qr in ['dev_queries','train_512k']:
        target=ROOT/'truth'/ds/qr;tp=target/ds/'density_truth_receipt.json';jid='bench4m-'+ds+'-truth-'+qr
        args=[PYTHON,'-m','experiments.benchmark_20261019.truth_roles','--manifest',mp['path'],'--out',target,
            '--query-batch','128','--reference-tile','262144','--resident-reference-bytes',str(4*1024**3),
            '--stage-reference-bytes',str(16*1024**3),'--staging-chunk-rows','8192',
            '--audit-queries','4','--global-audit-queries','4','--query-role',qr,
            '--reference-panel','ref-train-4m','--reference-panel','ref-heldout']
        if qr!='dev_queries':args+=['--query-prefix-rows','4096']
        job(jid,args,gpu=True,seconds=3600,threads=4,memory=24,disk=.04,
            outputs=[tp],dependencies=[admission],priority=75)
        entries.append(dict(dataset=ds,job=bind(ROOT/'specs'/(jid+'.job.json')),manifest=mp,
            query_role=qr,reference_populations=[4000000,1000000],role_audit=reg['role_audit']))
        review=ROOT/'reports/truth-reviews'/ds/(qr+'.json')
        job(jid+'-review',[PYTHON,'-m',MODULE+'.wiki_scores','truth-review',ds,qr],
            seconds=600,threads=2,memory=8,disk=.02,outputs=[review],
            dependencies=[tp,ROOT/'jobs'/jid/'receipt.json'],priority=21)
        for method in reg['methods']:
            deps=[review,root/method/'review.json',ROOT/'reports/benchmark-score-qualification-v1.json']
            if method.startswith('U'):deps.append(root/method/'projection/receipt.json')
            for panel in ['ref-train-4m','ref-heldout']:
                output=ROOT/'benchmark-scores'/ds/method/qr/panel/'summary.json'
                job('bench4m-'+ds+'-'+method+'-score-'+qr+'-'+panel,
                    [PYTHON,'-m',MODULE+'.wiki_scores',ds,method,qr,panel],
                    gpu=True,seconds=300,threads=4,memory=16,disk=.04,outputs=[output],dependencies=deps,priority=22)
    immutable(admission,dict(status='admitted',failures=[],jobs=entries,scope='Existing original train4M and heldout1M roles only; original12M union unavailable.',
        registration=bind(ROOT/'registrations/wikipedia4m-partial-v1.json'),
        protected_roles_opened=False,registered_utc=now()))
    for method in reg['methods']:
        deps=[ROOT/'benchmark-scores'/ds/method/qr/panel/'summary.json'
            for qr in ['dev_queries','train_512k'] for panel in ['ref-train-4m','ref-heldout']]
        job('bench4m-'+ds+'-'+method+'-four-panel-review',[PYTHON,'-m',MODULE+'.wiki_score_review',ds,method],
            seconds=600,threads=2,memory=8,disk=.03,
            outputs=[ROOT/'reports/benchmark-score-reviews'/ds/(method+'.json')],dependencies=deps,priority=25)


if __name__=='__main__':run()
