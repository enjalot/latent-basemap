"""P5 initial PCA-prefix, storage precision and separate display readouts."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import numpy as np

REG=ROOT/'registrations/code-prefix-precision-v1.json'
OUT=ROOT/'reports/code-prefix-precision-v1.json'
FOLDER=ROOT/'targets/code-prefix-precision-v1'


def register():
    from experiments.openalex_scale48_20261024 import public_source
    from experiments.benchmark_20261019 import metrics,truth
    matrix=SCALE48/'reports/benchmark-matrix-initial-v1.json'
    record=next(v for v in read(matrix)['conditions'] if v['dataset']=='monet-dino-full')
    base=read(checked(record['baseline2m_spec']));fit=Path(base['output_dir'])/'fit_receipt.json'
    assert read(fit)['status']=='complete'
    immutable(REG,dict(status='registered',experiment_id='BDS-P5-code-prefix-precision-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),portfolio=bind(ROOT/'registrations/portfolio-v1.json'),
        source=bind(__file__),source_reader=bind(public_source.__file__),metric=bind(metrics.__file__),
        truth_source=bind(truth.__file__),matrix=bind(matrix),manifest=record['role_manifest'],
        baseline_spec=record['baseline2m_spec'],baseline_fit=bind(fit),
        question='What retrieval/byte frontier already exists for nested training-only PCA prefixes, how much does reference precision change it, and what does a separate small linear display decoder retain?',
        population=dict(dataset='monet-dino-full',stored_contract='Existing1536D DINO FP16 source decoded toFP32, then unit-normalized for PCA/source truth; no raw-image claim.',
            pca_fit='65536 evenly spaced positions in train_2m, frozen before values',
            queries='256 evenly spaced existing exposed dev_queries positions',
            references='16384 evenly spaced ref_heldout positions; conditional reference subpanel, not full1M or103M',
            identity='Retained paired full/PCA role manifest closes source identities, exact vectors, SSCD clusters and externally protected roles. Query uncertainty uses its saved full identity-component array.'),
        pca='FP64 mean/covariance on normalized training rows; descending eigenvectors, canonical largest-loading sign; save top96 asFP32. Width16/32/96 each gets its own FP32 unit normalization after prefix projection.',
        arms=dict(widths=[16,32,96],reference_precision=['fp32','fp16','int8'],
            query_precision='FP32 for all arms',
            fp16='Normalize once in FP32, encodeFP16, decodeFP32 without renormalizing.',
            int8='Per-channel max-absolute normalized TRAINING code/127; round-to-nearest-even, clip[-127,127], decodeFP32 without renormalizing; record clipping.',
            display='For each width, fit a separate affine ridge decoder to retained native2 training coordinates, penalty.001 on mean squared normal equations, unpenalized bias. DecodeFP32 code only. Native2 and PCA-first2 are separate controls; richer retrieval is never called better display.'),
        metrics='Exact original1536D cosine top15 with complete FP32 ties. Exhaustive FP64 map/code squared-distance ranks with complete ties, six budgets, zero/inverse tails, source excess, density/collisions. Every reference remains eligible.',
        decisions='Initial conditional diagnostic, no promotion. A20% byte saving at B15/B250 noninferiority within.005 motivates followup; report paired95% descriptive intervals rather than select a winner on point means. Learned independent/nested codes remain a separate future contrast.',
        stopping='One fixed PCA fit, three widths and three precisions; no calibration on queries. No decoder/quantization parameter sweep.',
        forecast=dict(gpu_hours=0,cpu_core_hours=1.0,hard_wall_seconds=1800,threads=4,memory_gib=12,storage_gib=.2)))
    enqueue(spec('code-prefix-precision-v1',MODULE+'.code_precision',['run'],threads=4,memory=12,
        seconds=1800,disk=.2,outputs=[OUT],card='P5',experiment='BDS-P5-code-prefix-precision-v1',
        registration=REG,sources=[__file__,Path(__file__).with_name('common.py'),public_source.__file__,metrics.__file__,truth.__file__]))


def norm(x):
    a=np.asarray(x,np.float32);n=np.linalg.norm(a,axis=1,keepdims=True)
    return np.divide(a,n,out=np.zeros_like(a),where=n>0)


def run():
    from scipy.linalg import eigh
    from scipy.stats import spearmanr
    from threadpoolctl import threadpool_limits
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.openalex_scale48_20261024 import recall_budget_core
    from experiments.benchmark_20261019 import truth,metrics
    from .p1_evaluate import bootstrap
    started=time.monotonic();r=read(REG)
    for key in ['source','source_reader','metric','truth_source']:checked(r[key])
    manifest=read(checked(r['manifest']));base=read(checked(r['baseline_spec']));fit=read(checked(r['baseline_fit']))
    FOLDER.mkdir(parents=True,exist_ok=False)
    source=Source('monet-dino-full')
    ti=np.linspace(0,len(source.arrays('train_2m')[0])-1,65536,dtype=np.int64)
    qp=np.linspace(0,len(source.arrays('dev_queries')[0])-1,256,dtype=np.int64)
    rp=np.linspace(0,len(source.arrays('ref_heldout')[0])-1,16384,dtype=np.int64)
    qi=source.arrays('dev_queries')[1][qp].astype(np.int64);ri=source.arrays('ref_heldout')[1][rp].astype(np.int64)
    components=Path(r['manifest']['path']).parent/manifest['role_identity_component_arrays']['dev_queries']
    assert sha(components)==manifest['role_identity_component_sha256']['dev_queries']
    groups=np.load(components)[qp]
    with threadpool_limits(limits=4):
        tick=time.monotonic();x=source.vectors('train_2m',ti,normalize=True)
        q=source.vectors('dev_queries',qp,normalize=True);refs=source.vectors('ref_heldout',rp,normalize=True)
        source.close();gather_seconds=time.monotonic()-tick
        tick=time.monotonic();mean=x.mean(0,dtype=np.float64);center=x.astype(np.float64)-mean
        cov=center.T@center/len(x);e,b=eigh(cov,subset_by_index=[len(mean)-96,len(mean)-1])
        b=b[:,::-1];e=e[::-1];sign=np.sign(b[np.argmax(np.abs(b),axis=0),np.arange(96)]);b*=sign
        orth=float(np.max(np.abs(b.T@b-np.eye(96))));residual=float(np.max(np.abs(cov@b-b*e)))
        assert orth<1e-10 and residual<1e-10
        mean=mean.astype(np.float32);basis=b.astype(np.float32);del center,cov,b
        pca_seconds=time.monotonic()-tick
        rawtrain=(x-mean)@basis;rawq=(q-mean)@basis;rawref=(refs-mean)@basis
        native={role:fit['inference_roles'][role]['coordinates'] for role in ['train','dev_queries','ref_heldout']}
        for a in native.values():assert sha(a['path'])==a['sha256']
        target=np.load(native['train']['path'],mmap_mode='r')[ti]
        tick=time.monotonic();t=truth.build_truth(q,refs,qi,ri,'cosine');truth_seconds=time.monotonic()-tick
        truth_receipt=truth.save_truth(t,FOLDER/'truth')
        np.savez(FOLDER/'roles.npz',training_positions=ti,query_positions=qp,reference_positions=rp,
            query_ids=qi,reference_ids=ri,query_components=groups)
        scores={};raw_scores={};codes={};timings={};clipping={};bytes_profile={};decoders={}
        for width in [16,32,96]:
            tick=time.monotonic();train=norm(rawtrain[:,:width]);cq=norm(rawq[:,:width]);cr=norm(rawref[:,:width])
            projection_seconds=time.monotonic()-tick
            scale=np.maximum(np.max(np.abs(train),axis=0)/127,np.finfo(np.float32).tiny).astype(np.float32)
            for precision in ['fp32','fp16','int8']:
                key=f'pca{width}-{precision}'
                tick=time.monotonic()
                if precision=='fp32':encoded=cr.copy();decoded=encoded
                elif precision=='fp16':encoded=cr.astype(np.float16);decoded=encoded.astype(np.float32)
                else:encoded=np.clip(np.rint(cr/scale),-127,127).astype(np.int8);decoded=encoded.astype(np.float32)*scale
                codec_seconds=time.monotonic()-tick
                clipping[key]=float(np.mean(np.abs(cr/scale)>127)) if precision=='int8' else 0.
                path=FOLDER/(key+'.npy');np.save(path,encoded)
                codes[key]=(cq,decoded);bytes_profile[key]=dict(reference_payload_bytes=encoded.nbytes,
                    actual_npy_bytes=path.stat().st_size,coordinate_bytes_per_row=encoded.dtype.itemsize*width,
                    scale_bytes=int(scale.nbytes) if precision=='int8' else 0,
                    mean_basis_logical_bytes=int(mean.nbytes+basis[:,:width].nbytes),
                    shared_ids_bytes=int(ri.nbytes),index_bytes=0,index_status='No ANN index built; exhaustive scoring only.')
                timings[key]=dict(prefix_normalization_seconds=projection_seconds,codec_seconds=codec_seconds)
            design=np.column_stack((train,np.ones(len(train),np.float32))).astype(np.float64)
            normal=design.T@design/len(design);penalty=np.eye(width+1)*.001;penalty[-1,-1]=0
            decoder=np.linalg.solve(normal+penalty,design.T@target/len(design)).astype(np.float32)
            tick=time.monotonic();dq=np.column_stack((cq,np.ones(len(cq),np.float32)))@decoder
            dr=np.column_stack((cr,np.ones(len(cr),np.float32)))@decoder
            timings[f'display{width}']=dict(decode_seconds=time.monotonic()-tick,decoder_parameter_bytes=decoder.nbytes)
            codes[f'display{width}']=(dq,dr);decoders[str(width)]=decoder
            np.savez(FOLDER/f'model{width}.npz',mean=mean,basis=basis[:,:width],int8_scales=scale,display_decoder=decoder)
        codes['native2']=(np.load(native['dev_queries']['path'])[qp],np.load(native['ref_heldout']['path'])[rp])
        codes['pca-first2']=(rawq[:,:2],rawref[:,:2])
        for key,(qm,rm) in codes.items():
            tick=time.monotonic();result=metrics.score_exact(qm,rm,qi,ri,t,
                scaled_fractions=(.0001,.001,.01),query_source=q,reference_source=refs,source_metric='cosine')
            inverse=recall_budget_core.inverse(result)
            path=FOLDER/(key+'-scores.npz');np.savez(path,**{k:a for k,a in result.items() if isinstance(a,np.ndarray)},
                **{'inverse-'+k:a for k,a in inverse.items() if isinstance(a,np.ndarray)})
            radii=np.sqrt(result['map_top15_distance_squared'][:,-1]);rho=float(spearmanr(t['cutoff'],radii).statistic)
            scores[key]=dict(arrays=bind(path),means=result['recall'].mean(0).tolist(),
                zero_fraction=(result['recall']==0).mean(0).tolist(),coverage_mean=float(result['coverage'].mean()),
                inverse=recall_budget_core.describe(inverse),source_excess=metrics._distance_excess_summary(result['top15_source_distance_excess']),
                density=dict(source_map_k15_radius_spearman=rho if np.isfinite(rho) else None,
                    exact_reference_coordinate_collisions=len(rm)-len(np.unique(rm,axis=0))),
                scoring_seconds=time.monotonic()-tick)
            raw_scores[key]=result['recall'];print(key,scores[key]['means'],flush=True)
        contrasts={}
        for width in [16,32,96]:
            for precision in ['fp16','int8']:
                key=f'pca{width}-{precision} minus pca{width}-fp32'
                contrasts[key]=bootstrap(raw_scores[f'pca{width}-{precision}']-raw_scores[f'pca{width}-fp32'],groups)
            contrasts[f'display{width} minus native2']=bootstrap(raw_scores[f'display{width}']-raw_scores['native2'],groups)
        for low,high in [(16,32),(32,96)]:
            contrasts[f'pca{high}-fp32 minus pca{low}-fp32']=bootstrap(raw_scores[f'pca{high}-fp32']-raw_scores[f'pca{low}-fp32'],groups)
        immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),
            roles=bind(FOLDER/'roles.npz'),truth=truth_receipt,scores=scores,contrasts=contrasts,
            bytes=bytes_profile,timings=timings,reference_clipping_fraction=clipping,
            qualification=dict(pca_orthogonality_max_error=orth,pca_covariance_residual_max_error=residual,
                source_manifest_verified=True,role_identity_components_verified=True),
            preparation_seconds=dict(gather=gather_seconds,pca_fit=pca_seconds,source_truth=truth_seconds),
            decisions=dict(validity='Training-only fit/calibration; unchanged stored source contract and identity-disjoint public roles.',
                mechanism='PCA prefix capacity, reference quantization and separate affine display readout.',
                utility='Conditional256-query/16384-reference retrieval and display frontiers; learned nested codes remain untested.',promotion='not_assessed'),
            limitations=['No full1M/103M inference, ANN latency or independent confirmation.',
                'Display decoder targets native2; it tests compact readout fidelity, not a new display objective.',
                'Coordinate/model/decoder/ID bytes are separate; no index is included.'],
            elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
