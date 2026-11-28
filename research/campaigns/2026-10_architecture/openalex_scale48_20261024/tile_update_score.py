"""Local operational quality; never presented as global-map benchmark recall."""
from .common import *
from .tile_update_fit import episode
from .tile_update_data import micro
from experiments.openalex_windows_20261024.query_geometry_core import proposals,scores,full_scores
from experiments.benchmark_20261019 import metrics
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
from experiments.benchmark_20261019.review_development_reports import bootstrap
from experiments.metrics.density_v3 import low_d_radii,spearman
from scipy.spatial import cKDTree
import numpy as np
import sys
import time


ARMS=['frozen_insert','warm250','cold1000','restricted512']


def insert(coords,a):
    upper=np.nextafter(a['upper'],a['lower']);near=a['query_neighbors']
    initial=micro(coords,near,a['query_gram'],a['lower'],upper);tree=cKDTree(coords)
    radius=max(float(np.median(tree.query(coords,k=16,workers=1)[0][:,15])),1e-6)
    result=np.empty_like(initial)
    def one(row):
        positive=coords[near[row]];positions=proposals(positive,initial[row],initial[row],a['lower'],upper,radius)
        values=scores(tree,coords,positions,positive);pick=int(np.argmax(values))
        np.testing.assert_array_equal(full_scores(coords,positions[[0,pick]],positive),values[[0,pick]])
        return positions[pick]
    for i in range(len(result)):result[i]=one(i)
    for i in [127,64,0]:np.testing.assert_array_equal(one(i),result[i])
    assert np.all((result>=a['lower'])&(result<a['upper']))
    assert (np.linalg.norm(result-initial,axis=1)<=radius+1e-10).all()
    return result


def run():
    manifest=ROOT/'data/tile-updates/complete.json';m=read(manifest);records=[]
    for b in m['episodes']:
        p,r,a=episode(b['path']);truth={}
        for role,tb in r['truth'].items():
            assert bind(tb['path'])==tb;meta,arr=_load_truth_panel(Path(tb['path']).parent);truth[role]={**meta,**arr}
        for arm in ARMS:
            start=time.monotonic();fp=ROOT/'tile-updates'/arm/f'cell{r["cell"]:04d}'/'fit.json';fit=read(fp)
            assert fit['status']=='complete' and fit['episode']==bind(p)
            assert bind(fit['coordinates']['path'])==fit['coordinates'];coords=np.load(fit['coordinates']['path']);query=insert(coords,a)
            out=fp.parent/'scores';out.mkdir();summaries={}
            for role,xy,ids,src in [('references',coords[a['evaluated_reference_positions']],a['ids'][a['evaluated_reference_positions']],a['source'][a['evaluated_reference_positions']]),
                ('queries',query,a['query_ids'],a['query_source'])]:
                score=metrics.score_exact(xy,coords,ids,a['ids'],truth[role],budgets=metrics.PRIMARY_BUDGETS,scaled_fractions=metrics.SCALED_FRACTIONS,
                    query_source=src,reference_source=a['source'],source_metric='cosine')
                assert (score['coverage']==1).all();files={}
                for key,value in score.items():
                    if isinstance(value,np.ndarray):
                        path=out/(role+'.'+key+'.npy');np.save(path,value);files[key]=bind(path)
                summaries[role]=dict(means=score['recall'].mean(axis=0).tolist(),summary=metrics._summary(score),arrays=files,
                    source_distance_excess=metrics._distance_excess_summary(score['top15_source_distance_excess']))
                if role=='references':
                    count=r['reference_eval_old'];old=score['recall'][:count].mean(axis=0);new=score['recall'][count:].mean(axis=0)
                    summaries[role].update(old_means=old.tolist(),incoming_means=new.tolist(),
                        population_weighted_means=((old*r['old_count']+new*r['incoming_count'])/r['reference_count']).tolist(),
                        sampling='Separate uniform old/new reference samples;report weighted population mean plusboth strata. These are fitted-point diagnostics.')
            hd=a['source_radius'];ld=low_d_radii(coords,a['evaluated_reference_positions'],threads=1);mask=hd>.001
            qp=out/'query_coordinates.f64.npy';np.save(qp,query)
            sp=out/'summary.json';write(sp,dict(status='complete',arm=arm,cell=r['cell'],fit=bind(fp),episode=bind(p),scores=summaries,
                independent_query_coordinates=bind(qp),independent_request_replay=True,
                query_rule='Source10% microchart plus577 positive barycentric proposals,exact within-tile source15 selection;noqueryFermi stage. Same frozen rule for every update arm.',
                local_radius_spearman_sample=float(spearman(hd[mask],ld[mask])),radius_source_only_eligible=int(mask.sum()),
                radius_sampling='Same balanced old/new fitted-anchor sample,not the campaign10Kdensity-v3pool;diagnostic only.',
                reference_universe=r['reference_universe'],local_quality_only=True,source=bind(Path(__file__)),
                elapsed_seconds=time.monotonic()-start,completed_utc=now()))
            records.append(bind(sp));print('TILE UPDATE SCORE',r['cell'],arm,summaries['queries']['means'],flush=True)
    write(ROOT/'reports/tile-update-score-index-v1.json',dict(status='complete',records=records,source=bind(Path(__file__)),completed_utc=now()))


def readout():
    from .public_source import Source
    source=Source('openalex-denseon');mp=Path(source.record['role_manifest']['path']);m=read(mp)
    gp=Path(m['role_identity_component_arrays']['ref_heldout']);gp=gp if gp.is_absolute() else mp.parent/gp
    assert sha(gp)==m['role_identity_component_sha256']['ref_heldout'];groups=np.load(gp,mmap_mode='r');source.close()
    records=[]
    for b in read(ROOT/'data/tile-updates/complete.json')['episodes']:
        p,r,a=episode(b['path'],{'query_rows'});basepath=ROOT/'tile-updates/frozen_insert'/f'cell{r["cell"]:04d}'/'scores/summary.json'
        baseline=read(basepath);ba=baseline['scores']['queries']['arrays'];control=np.load(ba['recall']['path']);g=groups[a['query_rows']]
        for arm in ARMS:
            sp=ROOT/'tile-updates'/arm/f'cell{r["cell"]:04d}'/'scores/summary.json';s=read(sp);fit=read(s['fit']['path'])
            delta=np.load(s['scores']['queries']['arrays']['recall']['path'])-control
            records.append(dict(cell=r['cell'],arm=arm,old_count=r['old_count'],incoming_count=r['incoming_count'],query_count=128,
                queries=s['scores']['queries']['means'],query_delta_from_frozen_insertion=delta.mean(axis=0).tolist(),
                query_paired_family_ci95=[bootstrap(delta[:,j],g).tolist() for j in range(6)],
                fitted_old=s['scores']['references']['old_means'],fitted_incoming=s['scores']['references']['incoming_means'],
                fitted_population_weighted=s['scores']['references']['population_weighted_means'],
                local_radius_spearman_sample=s['local_radius_spearman_sample'],
                patch_point_bytes=fit['patch_point_bytes'],whole_tile_point_bytes=fit['whole_tile_point_bytes'],
                changed_old_fraction=fit['old_coordinate_changes_fraction'],old_movement=fit['old_movement_over_previous_map15_radius_quantiles'],
                timing=fit['timing'],hardware='GPU' if arm=='restricted512' else 'CPU',score=bind(sp),fit=s['fit']))
    timing=ROOT/'reports/tile-update-single-batch-timing-v1.json';assert read(timing)['status']=='complete'
    write(ROOT/'reports/round05-tile-update-readout-v1.json',dict(status='complete',records=records,batch_timing=bind(timing),
        registration=bind(ROOT/'registrations/round05-tile-updates-v1.json'),
        limits='Purposively selected owner populations andspatial neighborhood,not a representative global-map sample. Local source-neighbor universe;localFFRcannot be compared withglobal1M/4M/8MFFR. Fitted recall and128independent public queries per tile are separate. Pointwise intervals,not selection adjusted. CPU andGPU latencies are separately labeled.',
        source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':{'run':run,'readout':readout}[sys.argv[1]]()
