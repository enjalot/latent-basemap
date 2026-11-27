"""Extend the unchanged UMAP3D recipe to actual4M OpenAlex support."""
from .common import *
from .stage_benchmarks import job
from experiments.benchmark_20261019.methods import recipe
import copy


def run():
    ds='openalex-denseon';method='U3-d';root=ROOT/'benchmarks'/ds/'4m';sd=root/'specs'
    base=sd/'U2-d.admission-v2.json';spec=copy.deepcopy(read(base))
    spec.update(method=method,dimension=3,output_dir=str(root/method));sp=sd/(method+'.json');immutable(sp,spec)
    oldfreeze=BENCH/'registrations/evaluation-freeze-v1.json';f=read(oldfreeze)
    freeze=ROOT/'registrations/openalex4m-U3-d-recipe-freeze-v1.json'
    immutable(freeze,dict(schema='benchmark-frozen-evaluation-recipes-v1',status='frozen',
        frozen_utc=now(),cells=[dict(dataset=ds,method=method,training_size=4000000)],cell_count=1,
        recipes=dict(umap=f['recipes']['umap']),recipe_sources=f['recipe_sources'],
        parent_freeze=bind(oldfreeze),scope='Additional4M UMAP3D comparison for neural and voxel research; unchanged canonical UMAP recipe and original public roles.',
        selection_note='Public2M UMAP3D results were inspected before this4M extension; no confirmatory inference or unseen-method claim.',
        test_outcomes_accessed_before_freeze=False))
    contract=copy.deepcopy(read(sd/'U2-d.admission-v2.runtime.json'))
    contract.update(fit_spec_path=str(sp),fit_spec_sha256=sha(sp),effective_recipe=recipe(method,dimension=3,seed=42,n_epochs=None),
        runtime_receipt_path=str(root/'runtime'/(method+'-receipt.json')))
    cp=sd/(method+'.runtime.json');immutable(cp,contract)
    basejob=read(ROOT/'specs/bench4m-openalex-denseon-U2-d-admission-v2.job.json');args=list(basejob['argv']);args[-2:]=[str(cp),str(sp)]
    ident='bench4m-'+ds+'-'+method;fit=root/method/'receipt.json';review=root/method/'review.json';jr=ROOT/'jobs'/ident/'receipt.json'
    deps=read(ROOT/'queue/bench4m-openalex-denseon-U2-d-admission-v2.json')['dependencies']
    job(ident,args,fit=True,seconds=10800,threads=4,memory=64,disk=1.3,outputs=[fit,contract['runtime_receipt_path']],dependencies=[*deps,freeze],priority=68,env=basejob['env'])
    role=BENCH/'reports/openalex-rowwise-role-independent-audit-v1.json'
    job(ident+'-review',[PYTHON,'-m','experiments.benchmark_20261019.review_umap_fit','--fit',fit,'--role-audit',role,'--job',jr,'--freeze',freeze,'--output',review],
        seconds=600,threads=2,memory=12,disk=.02,outputs=[review],dependencies=[fit,jr],priority=20)
    ps=sd/(method+'.projection.json');pr=root/method/'projection/receipt.json'
    job(ident+'-projection-admission',[PYTHON,'-m',MODULE+'.benchmark_followups','projection',ds,method],
        seconds=180,threads=2,memory=4,disk=.01,outputs=[ps],dependencies=[review,root/'source-search/search_receipt.json'],priority=25)
    job(ident+'-projection',['/data/latent-basemap/umap06dev-env/bin/python',REPO/'experiments/benchmark_20261019/projection_only.py',ps],
        seconds=12000,threads=4,memory=12,disk=.16,outputs=[pr],dependencies=[ps],priority=65)
    scoredeps=[]
    for qr in ['dev_queries','train_512k']:
        for panel in ['ref-train-4m','ref-heldout','3x-train-4m']:
            out=ROOT/'benchmark-scores'/ds/method/qr/panel/'summary.json';jid=ident+'-score-'+qr+'-'+panel
            job(jid,[PYTHON,'-m',MODULE+'.benchmark_scores',ds,method,qr,panel],
                gpu=True,seconds=600,threads=4,memory=16,disk=.05,outputs=[out],dependencies=[review,pr,ROOT/'reports/benchmark-score-qualification-v1.json'],priority=28)
            scoredeps.extend([out,ROOT/'jobs'/jid/'receipt.json'])
    job(ident+'-six-panel-review',[PYTHON,'-m',MODULE+'.benchmark_score_review',ds,method],
        seconds=240,threads=2,memory=8,disk=.02,outputs=[ROOT/'reports/benchmark-score-reviews'/ds/(method+'.json')],dependencies=scoredeps,priority=23)
    key=ds+'-4000000-'+method
    for role,n,fp,alias in [('train_4m',4000000,fit,'train'),('ref_heldout',1000000,pr,'ref_heldout')]:
        source=ROOT/'data/density'/ds/f'{role}-prefix{n}/complete.json';dr=ROOT/'registrations/benchmark-density'/key/(role+'.json');out=ROOT/'reports/benchmark-density'/key/(role+'.json')
        job(f'density-matrix-admit-{key}-{role}',[PYTHON,'-m',MODULE+'.density_stage',fp,source,dr,out,alias],
            seconds=180,threads=1,memory=4,disk=.01,outputs=[dr],dependencies=[source,fp,review],priority=92)
        job(f'density-matrix-map-{key}-{role}',[PYTHON,'-m',MODULE+'.density_map',dr],
            seconds=600,threads=4,memory=6,disk=.01,outputs=[out],dependencies=[dr],priority=93)
        po=ROOT/'reports/density-anchor-policy/benchmark'/key/(role+'.json')
        job(f'density-matrix-pool-{key}-{role}',[PYTHON,'-m',MODULE+'.density_pool_check',out,po],
            seconds=120,threads=1,memory=2,disk=.01,outputs=[po],dependencies=[out],priority=94)
    immutable(ROOT/'registrations/openalex4m-U3-d-matrix-extension-v1.json',dict(status='registered',recipe_freeze=bind(freeze),fit_spec=bind(sp),runtime_contract=bind(cp),
        source_role_manifest=bind(spec['role_manifest_path']),dimension=3,training_rows=4000000,query_rows=4096,
        query_roles=['dev_queries','train_512k-prefix4096'],panels=['train4M','heldout1M','train4M_plus_projection8M'],
        density_universes=['train4M','heldout1M'],source=bind(Path(__file__)),registered_utc=now()))


if __name__=='__main__':run()
