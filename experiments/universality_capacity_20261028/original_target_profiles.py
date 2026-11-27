"""Score unchanged MONET maps against original-DINO and PCA source targets."""
from .common import *
from .jobs import spec, enqueue
from . import sources, density_scores, profiles, native_space
import numpy as np
import sys, time

REG=ROOT/'registrations/U0-original-target-map-profiles-v1.json'


def register():
    from experiments.benchmark_20261019 import metrics,map_rank_tree,truth
    files=[__file__,sources.__file__,density_scores.__file__,profiles.__file__,native_space.__file__,metrics.__file__,map_rank_tree.__file__,truth.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U0-original-target-map-profiles-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in files],
        motivation=bind(ROOT/'reports/original-dino-dev-v1.json'),
        question='Does the measured original-DINO/PCA source-target disagreement materially change map quality or the observed capacity/support tradeoff?',
        hypothesis='Representation-neighbor overlap does not by itself determine learned-map quality. Direct alternate-target scoring distinguishes target-definition sensitivity from trained-map neighborhood loss without adding loss fractions.',
        roster='All four already registered MONET2D full-horizon support1M/4M by width1024/2048 models, same1024 frozen dev-density queries, same clean1M references. No quality selection. Original-DINO truth and prior PCA/map outcomes are exposed development evidence; no confirmation claim.',
        controls='Reuse exactly the existing CPU FP32 map coordinates. Original DINO1536 and PCA768 source truth both use qualified exhaustive CPU FP64 cosine on FP32-normalized sources with complete ties. Match all query and reference identities and stable map-top15 exactly.',
        profiles='Full six-budget quality, tails, zero recovery, coverage, inverse budgets and original-source distance excess;2000 paired family-bootstrap changes for recall, zero events and inverse budgets. Density and map-neighbor identity must be unchanged because only targets change. Source-excess values remain representation-specific.',
        interpretation='Alternate source estimand, not a redefinition of primary PCA768 results, a native-DINO-trained architecture comparison, or a full-corpus result. Representation and map error fractions are not additive. No changed gates or promotion.',
        resources=dict(jobs=4,each_wall_bound_seconds=1200,threads=4,host_gib=8,disk_gib=.02,gpu_hours=0)))
    for n in [1000000,4000000]:
        for w in [1024,2048]:
            name=f'monet-n{n}-w{w}';p=ROOT/'density-scores'/(name+'-clean-r1000000.json')
            enqueue(spec('19-original-target-'+name,MODULE+'.original_target_profiles',['run',n,w],threads=4,memory=8,seconds=1200,disk=.02,
                outputs=[ROOT/'reports'/('original-target-map-'+name+'-v1.json')],card='U0',experiment='UC-U0-original-target-map-profiles-v1',registration=REG,sources=files,category='diagnostic'),
                [dict(path=str(p),status='complete'),dict(path=str(ROOT/'reports/original-dino-dev-v1.json'),status='complete')])


def run(n,w):
    from experiments.benchmark_20261019 import metrics,map_rank_tree
    from experiments.benchmark_20261019.truth import array_sha256
    started=time.monotonic();n,w=int(n),int(w)
    for b in read(REG)['sources']:checked(b)
    prp,m,erp,er,q,qm,allmap,mapping=density_scores.context('monet',n,w)
    nativep=ROOT/'reports/original-dino-dev-v1.json';native=read(nativep)
    basep=ROOT/'density-scores'/f'monet-n{n}-w{w}-clean-r1000000.json';base=read(basep)
    baseline=dict(np.load(checked(base['per_query']['current'])))
    pos=np.asarray(q['dense_positions'],np.int64);qi=q['ids'][pos]
    np.testing.assert_array_equal(qi,baseline['query_ids']);np.testing.assert_array_equal(pos,baseline['query_pack_positions'])
    assert base['projection']==bind(prp) and base['model']==m['model']
    source=sources.Source('monet');role=source.role('reference_clean',1000000);ri=role.ids
    assert native['reference_ids_set_sha256']==array_sha256(np.sort(np.asarray(ri,np.int64)))
    tr=density_scores.bind_truth(np.load(checked(native['truth'])),qi,ri)
    assert tr['query_ids_sha256']==native['query_ids_sha256']
    rm=allmap[mapping[:1000000]];rank_start=time.monotonic()
    rank=map_rank_tree.exact_map_rank_tree(qm[pos],rm,qi,ri,tr,dense_candidate_fraction=.1)
    result=metrics.score_exact(qm[pos],rm,qi,ri,tr,scaled_fractions=(.0001,.001,.01),rank_result=rank)
    rank_seconds=time.monotonic()-rank_start
    np.testing.assert_array_equal(result['budget_labels'],baseline['budget_labels'])
    np.testing.assert_array_equal(result['map_top15_reference_positions'],baseline['map_top15_reference_positions'])
    np.testing.assert_array_equal(result['map_top15_distance_squared'],baseline['map_top15_distance_squared'])
    def original(rows):
        x=source.store.read_rows(np.asarray(rows,np.int64),dtype=np.float32)
        assert x.shape==(len(rows),1536) and np.isfinite(x).all()
        norm=np.linalg.norm(x,axis=1,keepdims=True);assert np.all(norm>0)
        return (x/norm).astype(np.float64)
    qr=source.role('dev',4096);np.testing.assert_array_equal(qi,qr.ids[pos])
    query=original(qr.rows[pos]);top=result['map_top15_reference_positions'];assert np.all(top>=0)
    unique,inv=np.unique(top,return_inverse=True);x=original(role.rows[unique]);lookup=inv.reshape(top.shape)
    distance=np.empty(top.shape,np.float64)
    for i in range(len(qi)):
        xx=x[lookup[i]];y=query[i]
        distance[i]=1-np.clip(np.sum(xx*y,axis=1)/(np.linalg.norm(xx,axis=1)*np.linalg.norm(y)),-1,1)
    result['top15_source_distance_excess']=np.maximum(distance-tr['cutoff'][:,None],0)
    result['query_ids']=qi;result['query_pack_positions']=pos
    summary=density_scores.summarize(result,q['families'][pos])
    assert np.all(result['inverse_budget']>=0) and np.all(baseline['inverse_budget']>=0)
    delta=np.concatenate([result['recall']-baseline['recall'],(result['recall']==0).astype(float)-(baseline['recall']==0).astype(float),result['inverse_budget']-baseline['inverse_budget']],axis=1)
    names=['recall:'+str(x) for x in result['budget_labels']]+['zero:'+str(x) for x in result['budget_labels']]+['inverse:'+str(x) for x in profiles.TARGETS]
    ci=profiles.mean_intervals(delta,q['families'][pos]);changes={name:dict(mean=ci['mean'][j],ci95_percentile=ci['ci95_percentile'][j]) for j,name in enumerate(names)}
    # Target distributions have total mass1; bounded inclusion probabilities
    # make their total variation an upper bound on any recall difference.
    tv=1-np.asarray(tr['pca_fractional_overlap'])
    assert np.all(np.abs(result['recall']-baseline['recall'])<=tv[:,None]+1e-12)
    out=ROOT/'data/monet/original-target-profiles-v1';out.mkdir(exist_ok=True);p=out/f'n{n}-w{w}.npz'
    np.savez_compressed(p,**{k:v for k,v in result.items() if isinstance(v,np.ndarray)})
    immutable(ROOT/'reports'/f'original-target-map-monet-n{n}-w{w}-v1.json',dict(status='complete',registration=bind(REG),dataset='monet',training_n=n,width=w,
        update=650874,dimension=2,queries=1024,reference_rows=1000000,reference_policy='clean',projection=bind(prp),model=m['model'],fit=m['fit'],
        original_source_truth=bind(nativep),pca_profile=bind(basep),evaluation=bind(erp),per_query=bind(p),original_dino_profile=summary,
        paired_original_minus_pca=changes,paired_uncertainty=ci['scope'],map_density=base['density'],map_neighbors_and_coordinates_unchanged=True,
        recall_change_within_source_target_total_variation=True,selected_original_source_rows=len(unique),map_rank_seconds=rank_seconds,
        validity='Exact query/reference/model/coordinate identities matched; stable map-top15 and distances are bit-identical. Full source ties and map-rank intervals retained.',
        mechanism='Sensitivity of unchanged maps to the source-target definition; not a change to the model input or training graph.',utility='Full scoped profiles for both source definitions; original DINO quality measured directly.',promotion='Not assessed.',
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
