"""Registered three-scale factorial diagnostic of negative-window behavior."""
from .common import *
from . import negative_window_refinement_core as core
from . import projection_chunk_pilot as pilot
from . import benchmark_projection_costs_v2 as costs
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from .metric_inventory import score_records
import numpy as np
import sys
import time


REG=ROOT/'registrations/round16-negative-window-refinement-v1.json'
BASE=ROOT/'data/negative-window-refinement'


def load(binding):
    assert bind(binding['path'])==binding
    return np.load(binding['path'],mmap_mode='r')


def checked():
    r=read(REG);assert r['source']==bind(Path(__file__)) and r['core']==bind(core.__file__)
    q=read(core.QUAL);assert r['qualification']==bind(core.QUAL) and q['source']==r['core']
    for p,d in q['package_python_sources'].items():assert sha(p)==d
    assert r['validation_adapter']==bind(pilot.__file__)
    return r


def prepare(rows):
    started=time.monotonic();rows=int(rows);r=checked();c=next(x for x in r['scales'] if x['rows']==rows)
    for k in ['fit','review','projection','fit_spec','starting_coordinates','graph']:
        b=c[k];assert sha(b['path'])==b['sha256']
    fit=read(c['fit']['path']);review=read(c['review']['path']);projection=read(c['projection']['path']);fs=read(c['fit_spec']['path'])
    assert fit['status']==projection['status']=='complete' and review['status']=='passed' and not review['failures']
    assert review['fit_receipt']==c['fit'] and projection['fit_receipt_sha256']==c['fit']['sha256']
    assert fit['training_size']==rows and fit['parameters']['dimension']==2 and fit['parameters']['negative_sample_rate']==5
    reference=np.array(np.load(c['starting_coordinates']['path'],mmap_mode='r'),dtype=np.float32,order='C')
    assert reference.shape==(rows,2) and np.isfinite(reference).all()
    projections={}
    for role in ['dev_queries','ref_heldout']:
        pr=projection['projection_roles'][role]['projection'];sp=Path(pr['search_receipt_path'])
        assert sha(sp)==pr['search_receipt_sha256'];search=read(sp)
        group=search.get('query_results',{}).get(role)
        a=group['artifacts'] if group else search['artifacts']
        nn=a['nearest_indices' if group else 'nearest_indices.npy'];cs=a['cosine_similarities' if group else 'cosine_similarities.npy']
        projections[role]=dict(nearest_indices=nn['path'],cosine_similarities=cs['path'],
            search_receipt_path=str(sp),search_receipt_sha256=sha(sp),epochs=100,negative_sample_rate=5,seed=42)
    spec=dict(output_dir=str(BASE/str(rows)/'unused-canonical-output'),fit_receipt_path=c['fit']['path'],fit_receipt_sha256=c['fit']['sha256'],
        fit_spec_file_sha256=c['fit_spec']['sha256'],train_coordinate_content_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
        projection_batch_size=1024,projection_threads=4,projections=projections)
    specpath=BASE/str(rows)/'input-validation.json';immutable(specpath,spec)
    vf,vr,proof=pilot.validators();assert proof==read(pilot.QUAL)['validation_prefixes']
    context=vf(str(specpath));assert context['fit_receipt']==fit
    identity=dict(ids_path=str(Path(fs['roles']['train']['ids']).resolve()),ids_sha256=sha(fs['roles']['train']['ids']))
    roles={}
    for role,rs in projections.items():
        x=vr(role,rs,fs['roles'],fs['role_manifest_id'],identity,5,42)
        assert x['nearest'].shape==x['cosine'].shape==(4096 if role=='dev_queries' else 1000000,15)
        roles[role]=dict(nearest=bind(rs['nearest_indices']),cosine=bind(rs['cosine_similarities']),ids=bind(fs['roles'][role]['ids']),
            search_receipt=bind(rs['search_receipt_path']),spec=rs)
    immutable(BASE/str(rows)/'preflight.json',dict(status='passed',registration=bind(REG),scale=c,roles=roles,
        full_original_fit_and_role_contracts_validated=True,validation_spec=bind(specpath),validation_prefixes=proof,
        train_ids=bind(fs['roles']['train']['ids']),reference_content_sha256=spec['train_coordinate_content_sha256'],
        query_ids_excluded_from_graph_and_optimization=True,source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    print('Negative-window source bindings passed',rows,time.monotonic()-started,flush=True)


def fit(rows,arm):
    from scipy.sparse import load_npz
    started=time.monotonic();rows=int(rows);r=checked();c=next(x for x in r['conditions'] if x['rows']==rows and x['arm']==arm)
    pp=BASE/str(rows)/'preflight.json';p=read(pp);assert p['registration']==bind(REG)
    initial=load(p['scale']['starting_coordinates']);b=p['scale']['graph'];assert sha(b['path'])==b['sha256']
    graph=load_npz(b['path']);assert graph.format=='csr' and graph.shape==(rows,rows) and graph.nnz==b['nnz']
    graph.sort_indices();assert np.isfinite(graph.data).all() and (graph.data>0).all()
    graph_before=hashlib.sha256(graph.data.tobytes()+graph.indices.tobytes()+graph.indptr.tobytes()).hexdigest()
    prior_digest=hashlib.sha256(initial.tobytes()).hexdigest();assert prior_digest==p['reference_content_sha256']
    threshold=float(graph.data.max()/50);retained=int(np.sum(graph.data>=threshold));weights=float(graph.data.sum(dtype=np.float64))
    optimization=time.monotonic();xy=core.fit(graph,initial,c['window'],c['prior']);optimization=time.monotonic()-optimization
    assert xy.shape==(rows,2) and xy.dtype==np.float32 and np.isfinite(xy).all()
    assert hashlib.sha256(initial.tobytes()).hexdigest()==prior_digest
    assert hashlib.sha256(graph.data.tobytes()+graph.indices.tobytes()+graph.indptr.tobytes()).hexdigest()==graph_before
    folder=BASE/str(rows)/arm;folder.mkdir(parents=True,exist_ok=True);cp=folder/'train.npy';assert not cp.exists();np.save(cp,xy)
    immutable(folder/'fit.json',dict(status='complete',registration=bind(REG),preflight=bind(pp),condition=c,
        coordinates=bind(cp),rows=rows,dimension=2,all_evaluated_queries_fitted=False,query_interactions=False,
        query_rows_in_affinities=0,query_rows_in_repulsion=0,source=bind(Path(__file__)),core=bind(core.__file__),
        input_graph=p['scale']['graph'],starting_coordinates=p['scale']['starting_coordinates'],
        graph_before_edges=graph.nnz,graph_after_50_epoch_pruning_edges=retained,pruning_threshold=threshold,
        graph_input_weight=weights,retained_weight=float(graph.data[graph.data>=threshold].sum(dtype=np.float64)),
        original_saved_graph_and_coordinates_unchanged=True,optimizer_restarted=True,epochs=50,seed=42,
        optimizer_seconds=optimization,elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    print('Negative-window fit complete',rows,arm,optimization,time.monotonic()-started,flush=True)


def stage():
    q=read(core.QUAL);assert q['status']=='passed' and q['source']==bind(core.__file__)
    f=next(x for x in read(costs.REG)['records'] if x['dataset']=='jina-fineweb-en' and x['method']=='U2-d')
    inherited=f['historical']+[dict(training_rows=4000000,fit=bind(f['target_fit']),review=bind(f['target_review']),projection=bind(f['target_projection']))]
    records=score_records();scales=[];conditions=[];aliases=[]
    for h in inherited:
        n=h['training_rows'];fr=read(h['fit']['path']);rr=read(h['review']['path'])
        assert rr['status']=='passed' and rr['fit_receipt']==h['fit'] and not rr['failures']
        sc=next(x for x in records if x['family']=='canonical_benchmark' and x['dataset']=='jina-fineweb-en' and x['model']=='U2-d'
            and x['training_support_rows']==n and x['query_role']=='dev_queries' and x['reference_panel']=='ref-heldout')
        summary=read(sc['summary']['path']);truth=Path(summary['truth_dir']) if 'truth_dir' in summary else Path(summary['identity']['truth']['path']).parent
        scales.append(dict(rows=n,fit=h['fit'],review=h['review'],projection=h['projection'],fit_spec=bind(fr['config_path']),
            starting_coordinates=fr['coordinates']['train'],graph=fr['fit_state'],baseline_score=sc['summary'],
            baseline_validation=sc.get('validation'),truth=bind(truth/'truth.json'),
            source_density=str(ROOT/'data/density/jina-fineweb-en/ref_heldout-prefix1000000/complete.json')))
        configurations=core.settings(n)
        for arm,s in configurations.items():
            if n==2000000 and arm not in ['absolute_auto','global_auto']:
                aliases.append(dict(rows=n,arm=arm,same_effective_window_and_initial_prior_as='absolute_auto',qualification=bind(core.QUAL)))
            else:conditions.append(dict(rows=n,arm=arm,**s,initial_effective_prior=(s['window']/n)**.75 if s['prior'] is None else s['prior']))
    assert len(scales)==3 and len(conditions)==12 and len(aliases)==3
    for s in scales:
        n=s['rows'];pp=BASE/str(n)/'preflight.json';jid=f'r16-negative-window-{n}-preflight'
        job(jid,[pilot.UMAP_PYTHON,'-m',MODULE+'.negative_window_refinement','prepare',n],seconds=600,threads=4,memory=4,disk=.01,
            outputs=[pp],dependencies=[REG,core.QUAL,s['fit']['path'],s['review']['path'],s['projection']['path']],priority=39)
    for c in conditions:
        n,arm=c['rows'],c['arm'];jid=f'r16-negative-window-{n}-{arm}-fit'
        job(jid,[pilot.UMAP_PYTHON,'-m',MODULE+'.negative_window_refinement','fit',n,arm],fit=True,seconds=600,threads=4,
            memory={524288:6,2000000:16,4000000:24}[n],disk=.04,outputs=[BASE/str(n)/arm/'fit.json'],
            dependencies=[REG,BASE/str(n)/'preflight.json'],priority=54)
        validate(read(ROOT/'specs'/(jid+'.job.json')),read(ROOT/'campaign.json'))
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),core=bind(core.__file__),qualification=bind(core.QUAL),
        validation_adapter=bind(pilot.__file__),scales=scales,conditions=conditions,aliases=aliases,
        source_vectors_and_source_graph='Original reviewed canonical Fineweb U2-d graph and saved coordinate order at each support size.',
        matched_exposure='Every arm restarts Adam for50epochs with seed42,normal UMAP array-init recentering and1/50 maximum-weight pruning. No moments carried. All changes versus zero-extra-optimization baseline are shared by matched controls.',
        primary_contrast='fraction_auto minus absolute_auto separately at512K,2M(identity) and4M. Population fraction is floor(.1N)/N, reported exactly.',
        factorial_controls='At512K and4M, fraction_absolute_prior changes window with the absolute-window prior held fixed; absolute_fraction_prior changes the prior atfixed200Kwindow. Adaptation remains128samples andcan respond subsequently. The four cells separate initial locality/prior controls, not every later adaptive force.',
        unusual_arm='global_auto removes local negative selection using the fullNcandidate window andits native prior1. This deliberately contrasts local hard-negative mining with global repulsion; it is an exploratory joint change, not an isolated window coefficient.',
        literature=dict(title="On UMAP's True Loss Function",authors='Damrich andHamprecht',year=2021,
            url='https://proceedings.neurips.cc/paper_files/paper/2021/file/2de5d16682c3c35007e4e92982f1a2ba-Paper.pdf',
            relevance='Sampling can alter effective attraction/repulsion as data size changes. This motivates a controlled implementation audit; the paper analyzes a different optimizer, andits equations are not asserted todescribe thisAdam implementation.'),
        evaluation=dict(query_role='dev_queries',queries=4096,reference_role='ref_heldout',references=1000000,
            source_search='Reuse original receipt-qualified exact-source15 insertion inputs for each training support.',
            insertion='Unchanged frozen-reference100epoch,rate5,seed42 independent insertion forheldout references andqueries;1024batches withfreshsingle/reversewitnesses.',
            retrieval_budgets=[15,250,2000],fractional_budgets=[.0001,.001,.01],
            density='Reuse common heldout1M source-only anchor pool;eps0/.0001/.001/.01,Spearman,winsorizedlogPearson,zero radii,anchor-policy sensitivity,shape,collisions andcorrectedmass-conservingfog.',
            diagnostics='Source-distance excess,identity-family andsource-distance cohorts,broadgeometry andsource-region agreement where sourceinputs already exist.',
            uncertainty='2000pointwise paired identity-family bootstrap draws for allsixretrieval budgets; densityuses the frozen matchedsourceanchor policy. No optimizer-seed uncertainty or multiplicity/selection adjustment.',
            scaling='All12distinctcells admitted before outcomes;2Mduplicatecells remain explicit aliases,not additional replications. No screen selects whichscale ismeasured. Original canonical scores remain a separate zerorestart baseline.'),
        hypotheses='A fixedabsolute negativewindow changes relative locality andautomatic initialforceprior withsupport. Controlled differences may affect local recall anddensity; no assumed positive direction andno promise ofimprovement.',
        stage_scope='Input qualification and12boundedCPUfits now admitted; numerical insertion andscore producers mustbind thisfrozen evaluation before processing results. No change tocanonical benchmark recipes oroutputs.',
        protected_roles_opened=False,registered_utc=now()))
    print('Round16 registered',len(conditions),'distinct fits, three scales, three explicit aliases')


if __name__=='__main__':{'stage':stage,'prepare':prepare,'fit':fit}[sys.argv[1]](*sys.argv[2:])
