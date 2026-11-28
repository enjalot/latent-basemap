"""R29: separate between-owner and within-owner density corrections."""
from .common import *
from . import density_transport_core as core
from . import qualify_density_transport as qualification
from . import support_reference_transfer as matched
from .adaptive_reference_core import reference_prefix,recall
from .public_source import Source
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
from experiments.metrics.density_v3 import spearman
import multiprocessing as mp
import numpy as np
import time
import sys

MASTER=ROOT/'registrations/round29-density-transport-probe-v1.json'
BASE=ROOT/'data/density-transport-probe'
OUT=ROOT/'reports/round29-density-transport-probe-v1.json'
ARMS=['owner_size','owner_size_uniform','diffusion_radius','diffusion_uniform']


def validate():
    q=read(qualification.QUAL);r=read(MASTER)
    assert q['status']=='passed' and q['core']==bind(core.__file__) and q['source']==bind(qualification.__file__)
    assert r['source']==bind(Path(__file__)) and r['qualification']==bind(qualification.QUAL)
    for b in r['bound_sources']:assert bind(b['path'])==b
    for key in ['parent_fit','partition','graph']:assert bind(r[key]['path'])==r[key]


def prepare_worker(owner):
    from threadpoolctl import threadpool_limits
    t=time.monotonic();r=read(MASTER);fit=read(r['parent_fit']['path']);p=read(r['partition']['path'])
    g=read(r['graph']['path']);b=g['files'][owner];assert bind(b['path'])==b
    with np.load(b['path']) as graph:rows,indices=reference_prefix(graph['rows'],graph['indices'],1000000)
    owner_ids=np.load(p['owner']['path'],mmap_mode='r');assert np.all(owner_ids[rows]==owner)
    world=np.asarray(np.load(fit['coordinates']['path'],mmap_mode='r')[rows],np.float64)
    lower,upper=[np.load(p[k]['path'])[owner] for k in ['lower','upper']]
    assert np.all((world>=lower)&(world<upper))
    source=Source('openalex-denseon')
    with threadpool_limits(1):
        vectors=source.vectors('ref_heldout',rows,normalize=True)
        h=core.source_edge_radius(vectors,indices[:,1:16]);l=core.map_radius(world)
        native_sum=float(recall(world,indices[:,1:16]).sum())
    source.close();folder=BASE/'owners'/f'{owner:04d}';folder.mkdir(parents=True)
    path=folder/'input.npz';np.savez(path,rows=rows,world=world,source_radius=h,map_radius=l,
        positives=indices[:,1:16],lower=lower,upper=upper)
    rp=folder/'input.json';immutable(rp,dict(status='complete',owner=owner,population=len(rows),arrays=bind(path),
        graph=b,registration=bind(MASTER),source_radius_median=float(np.median(h)),map_radius_median=float(np.median(l)),
        source_radius_scope='Mean FP32-component Euclidean distance to the existing15 reference-only same-owner source-graph neighbors; not exact whole-reference density truth.',
        native_source_recall_sum=native_sum,source_vectors_read=len(rows),query_rows_read=0,
        elapsed_seconds=time.monotonic()-t,source=bind(Path(__file__)),completed_utc=now()))
    return bind(rp)


def prepare():
    validate();r=read(MASTER);p=read(r['partition']['path']);source=Source('openalex-denseon')
    source_ids=np.asarray(source.arrays('ref_heldout')[1][:1000000]);ids=np.load(p['ids']['path'],mmap_mode='r')
    np.testing.assert_array_equal(ids[:1000000],source_ids);source.close()
    t=time.monotonic()
    with mp.get_context('spawn').Pool(4) as pool:inputs=pool.map(prepare_worker,r['owners'],chunksize=1)
    details=[read(b['path']) for b in inputs]
    target,control,info=core.owner_factors([d['source_radius_median'] for d in details],
        [d['map_radius_median'] for d in details],[d['population'] for d in details],strength=.5)
    immutable(BASE/'prepared.json',dict(status='complete',registration=bind(MASTER),inputs=inputs,
        owner_factors={str(d['owner']):dict(target=float(a),control=float(b)) for d,a,b in zip(details,target,control)},
        factor_rule=info,ordered_reference_ids_replayed=True,queries_excluded_from_all_targets=True,
        elapsed_seconds=time.monotonic()-t,source=bind(Path(__file__)),completed_utc=now()))
    print('R29 inputs prepared:',sum(d['population'] for d in details),'reference-only rows.',flush=True)


def fit_worker(owner):
    from threadpoolctl import threadpool_limits
    t=time.monotonic();prep=read(BASE/'prepared.json');rp=BASE/'owners'/f'{owner:04d}'/'input.json';r=read(rp)
    assert r['registration']==bind(MASTER) and bind(r['arrays']['path'])==r['arrays']
    with np.load(r['arrays']['path']) as a:
        world=a['world'];h=a['source_radius'];l=a['map_radius'];lower=a['lower'];upper=a['upper'];near=a['positives']
    factors=prep['owner_factors'][str(owner)];outputs={};details={};metrics={}
    with threadpool_limits(1):
        for arm,key in [('owner_size','target'),('owner_size_uniform','control')]:
            outputs[arm]=core.homothety(world,lower,upper,factors[key]);details[arm]=dict(factor=factors[key])
        unit=(world-lower)/(upper-lower)
        for arm,target in [('diffusion_radius','source'),('diffusion_uniform','uniform')]:
            field,info=core.density_field(unit,h,l,target=target,strength=.25,size=48,sigma=1.5)
            transformed,flow=core.transport(unit,field)
            value=lower+transformed*(upper-lower)
            # The continuous no-flux box includes its walls; the stored owner
            # uses a half-open upper edge. This is only a final roundoff inset.
            upper_inset=np.nextafter(upper,lower)
            value=np.minimum(np.maximum(value,lower),upper_inset)
            outputs[arm]=value;details[arm]=dict(field=info,transport=flow)
        for arm in ARMS:
            value=outputs[arm]
            assert np.isfinite(value).all() and np.all((value>=lower)&(value<upper))
            metrics[arm]=dict(source_recall_sum=float(recall(value,near).sum()),
                movement_over_native_map15_radius_quantiles=np.quantile(np.linalg.norm(value-world,axis=1)/np.maximum(l,1e-12),[0,.5,.95,1]).tolist())
            outputs[arm+'_map_radius']=core.map_radius(value)
    path=rp.parent/'outputs.npz';np.savez(path,**outputs)
    receipt=rp.parent/'fit.json';immutable(receipt,dict(status='complete',owner=owner,population=r['population'],
        input=bind(rp),registration=bind(MASTER),arrays=bind(path),metrics=metrics,details=details,
        ownership_violations=0,query_rows_fitted=0,elapsed_seconds=time.monotonic()-t,
        source=bind(Path(__file__)),completed_utc=now()))
    return bind(receipt)


def fit():
    validate();r=read(MASTER);t=time.monotonic()
    with mp.get_context('spawn').Pool(4) as pool:receipts=pool.map(fit_worker,r['owners'],chunksize=1)
    immutable(BASE/'fits.json',dict(status='complete',registration=bind(MASTER),owners=receipts,
        elapsed_seconds=time.monotonic()-t,source=bind(Path(__file__)),completed_utc=now()))
    print('R29 four-arm fit screen complete:',len(receipts),'owners.',flush=True)


def correlation(h,l):
    mask=h>.001
    if mask.sum()<2 or np.ptp(h[mask])==0 or np.ptp(l[mask])==0:return None
    return float(spearman(h[mask],l[mask]))


def summarize():
    validate();reg=read(MASTER);prep=read(BASE/'prepared.json');fitted=read(BASE/'fits.json')
    h=[];radii={a:[] for a in ['native',*ARMS]};sums={a:0. for a in radii};owners=[];n=0
    for ib,fb in zip(prep['inputs'],fitted['owners']):
        i,f=read(ib['path']),read(fb['path']);assert f['input']==ib and i['owner']==f['owner']
        for b in [ib,fb,i['arrays'],f['arrays']]:assert bind(b['path'])==b
        with np.load(i['arrays']['path']) as a:h.append(a['source_radius']);radii['native'].append(a['map_radius'])
        with np.load(f['arrays']['path']) as a:
            for arm in ARMS:radii[arm].append(a[arm+'_map_radius']);sums[arm]+=f['metrics'][arm]['source_recall_sum']
        sums['native']+=i['native_source_recall_sum'];n+=i['population']
        owners.append(dict(owner=i['owner'],population=i['population'],input=ib,fit=fb,
            native_source_recall=i['native_source_recall_sum']/i['population'],
            arms={a:f['metrics'][a]['source_recall_sum']/i['population'] for a in ARMS}))
    h=np.concatenate(h);density={a:correlation(h,np.concatenate(v)) for a,v in radii.items()}
    assert len(h)==n;records=[];gate=reg['source_screen_gate']
    for arm in ARMS:
        control={'owner_size':'owner_size_uniform','diffusion_radius':'diffusion_uniform'}.get(arm)
        checks=None
        if control:
            checks=dict(source_recall=sums[arm]/n-sums['native']/n>=gate['minimum_source_B15_difference'],
                density_vs_native=density[arm] is not None and density['native'] is not None and density[arm]-density['native']>=gate['minimum_radius_correlation_gain'],
                density_vs_control=density[arm] is not None and density[control] is not None and density[arm]-density[control]>=gate['minimum_gain_over_matched_control'])
        records.append(dict(arm=arm,source_recall=sums[arm]/n,source_B15_difference=(sums[arm]-sums['native'])/n,
            owner_graph_radius_spearman=density[arm],matched_control=control,
            source_screen_checks=checks,admitted_to_full_source_screen=all(checks.values()) if checks else False))
    immutable(OUT,dict(status='complete',registration=bind(MASTER),prepared=bind(BASE/'prepared.json'),fits=bind(BASE/'fits.json'),
        reference_rows=n,source_radius_eligible_rows=int((h>.001).sum()),native_source_recall=sums['native']/n,
        native_owner_graph_radius_spearman=density['native'],arms=records,owners=owners,
        any_full_source_screen_admitted=any(a['admitted_to_full_source_screen'] for a in records),
        metrics_are_source_proxies_not_independent_query_results=True,query_truth_read=False,
        no_automatic_four_or_eight_million=True,source=bind(Path(__file__)),completed_utc=now()))
    print('R29 source-only probe:',records,flush=True)


def stage():
    q=read(qualification.QUAL);assert q['status']=='passed' and q['core']==bind(core.__file__)
    c=matched.paths(2,1000000);fp=ROOT/'fits'/c['cold']/'fit.json';f=read(fp);p=read(c['partition']);g=read(c['graph'])
    assert f['partition']==g['partition']==bind(c['partition']) and f['reference_count']==1000000
    owner=np.load(p['owner']['path'],mmap_mode='r')[:1000000];counts=np.bincount(owner)
    eligible=np.flatnonzero(counts>=256);ordered=eligible[np.lexsort((eligible,counts[eligible]))]
    owners=ordered[np.floor(np.linspace(0,1,16)*(len(ordered)-1)).astype(int)].tolist()
    assert len(set(owners))==16
    immutable(MASTER,dict(status='registered',round=29,source=bind(Path(__file__)),qualification=bind(qualification.QUAL),
        parent_fit=bind(fp),partition=bind(c['partition']),graph=bind(c['graph']),source_support_rows=2000000,
        reference_role='ref_heldout',reference_count=1000000,owners=owners,
        owner_selection='Sixteen evenly spaced population-order ranks among owners with at least256references; original owner ID breaks ties. No recall or density outcome selects owners.',
        input_procedure='Compute source radii from every selected reference and its existing15 same-owner reference-graph neighbors, using normalized FP32 source components. Queries and evaluation-density anchors are not training inputs. Source radii here are graph/owner-conditioned proxies, not the exact global density truth.',
        arms=dict(owner_size='Isotropic center contraction:clip(exp(.5*(log(median source radius/median map radius)-owner90thpercentile)),.5,1).',
            owner_size_uniform='Same scalar factor for every selected owner, matching the population-weighted geometric mean of the targeted factors.',
            diffusion_radius='Radius-ratio diffusion field inside each unit tile:source/map log radii each median-centered;difference clipped to±log4;exp(2*.25*difference);48x48 conservative bilinear grid,reflectingGaussian sigma1.5cells,5% mean-count unit prior;normalize field mean. Finite-volume Neumann heat transport to2 withRK4,maxdt.05,CFL.15.',
            diffusion_uniform='Same diffusion procedure and map radii, with a constant source-radius target within each tile.'),
        source_screen_gate=dict(minimum_source_B15_difference=-.002,minimum_radius_correlation_gain=.01,
            minimum_gain_over_matched_control=.005),
        source_screen='Point-count-weighted full-owner source15 recall and pooled owner-graph/source versus exact owner-map mean15-radius Spearman on source radii>.001. Both candidate families and both controls retained. No inferential claim from selected owners.',
        conditional_full_screen='Each passing candidate and its matched control may receive a separately bound full512-owner source screen. Recompute its normalization on allowners and repeat the same gates. Failed families close; no winner-only reselection.',
        conditional_query_gate='Before any independent-query result, the intended full-map criterion is global density correlation mean gain>=.01 with paired lower>0 versus native; four-start query B15 mean difference>=-.001 and all six recall lower bounds>=-.002, tileB15 lower>=-.002, and unchanged ownership/loading/coverage. These are density-first tradeoffs, not an assertion of higherB15. Full evaluators must be separately qualified and bound before use; no query or scale job is installed by this probe.',
        unusual_literature=dict(source='https://arxiv.org/html/physics/0401102v1',citation='Gastner and Newman (2004), Diffusion-based method for producing density equalizing maps',
            adaptation='Borrow density-driven transport and no-flux walls, using a different radius-ratio target within already fixed tiles. Finite-grid integration is not the paper\'s full geographic algorithm or its continuous guarantee.'),
        density_literature=dict(source='https://github.com/hhcho/densvis',citation='Narayan, Berger and Cho (2021), density-preserving visualization',
            distinction='Motivates preserving density as a separate goal; neither correction implements the den-SNE or densMAP objective.'),
        motivation=[bind(ROOT/'reports/density-owner-delivery-latest.json'),bind(ROOT/'reports/checkpoint-24h-v1.json')],
        bound_sources=[bind(core.__file__),bind(Path(__file__).with_name('adaptive_reference_core.py')),
            bind(Path(__file__).with_name('public_source.py')),bind(REPO/'experiments/metrics/density_v3.py')],
        resource_policy='Three queued stages:600s/4threads/8GiB preparation,600s/4threads/6GiB local fitting,120s/2threads/4GiB summary. No GPU, global map fit, query outcome or4M transfer in this probe.',
        protected_roles_opened=False,registered_utc=now()))
    for action,seconds,memory,threads,fit,out,deps in [
        ('prepare',600,8,4,False,BASE/'prepared.json',[MASTER,qualification.QUAL,fp,c['graph']]),
        ('fit',600,6,4,True,BASE/'fits.json',[MASTER,qualification.QUAL,BASE/'prepared.json']),
        ('summarize',120,4,2,False,OUT,[MASTER,qualification.QUAL,BASE/'fits.json'])]:
        ident='r29-density-transport-'+action
        job(ident,[PYTHON,'-m',MODULE+'.density_transport_probe',action],seconds=seconds,threads=threads,
            memory=memory,fit=fit,disk=.1,outputs=[out],dependencies=deps,priority=38)
        validate_job(read(ROOT/'specs'/(ident+'.job.json')),read(ROOT/'campaign.json'))
    print('R29 registered:',owners,'four arms; source-only screen.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
