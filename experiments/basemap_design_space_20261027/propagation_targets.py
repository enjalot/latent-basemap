"""P3: lazy, training-only probability-to-landmark-group signatures."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import numpy as np

REG=ROOT/'registrations/propagation-targets-v1.json'
OUT=ROOT/'reports/propagation-targets-v1.json'
FOLDER=ROOT/'targets/propagation-v1'


def register():
    graph=ROOT/'reports/allowed-training-graph-v1.json';g=read(graph)
    n=g['training_rows'];e=g['edge_count']
    immutable(REG,dict(status='registered',experiment_id='BDS-P3-propagation-targets-v1',
        created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),
        portfolio=bind(ROOT/'registrations/portfolio-v1.json'),graph=bind(graph),
        roles=bind(ROOT/'reports/data-roles-v1.json'),
        question='Do lazy propagation times1,4,16 provide distinct, numerically valid coarse relationships, and how sensitive are their group signatures to approximation?',
        adaptation='Pilot-induced graph has16269 isolated rows. Use the independently prepared full allowed graph with1983615 training rows and no isolated rows, preserving complete validation-family exclusion. No new relationships or source graph.',
        operator='Row-oriented P=.5*(I+D^-1 W), with isolated rows self-transitions. C[i,g]=1 for the group of row i. S_t=P^t C; each row is a probability over128 deterministic landmark groups.',
        landmarks=dict(count=128,seeds=[2026102731,2026102732],
            construction='SplitMix64 hash of frozen identity-component label xor seed, modulo128. Identical source families share groups. Groups are training-only hash partitions, not selected semantic landmarks.'),
        times=[1,4,16],precision='FP32 sparse propagation; saveFP16 signatures only after max per-row L1 quantization error<=.001. No diffusion-distance claim; probability signatures and JS are the analyzed targets.',
        qualification='Fixed weighted4-node oracle including an isolate plus512-node sparse symmetric oracle: compare repeated sparse propagation with exact dense matrix powers at all3 times. Max absolute difference<=2e-6; finite nonnegative rows; max row-mass error<=2e-5.',
        diagnostics=dict(sample='8192 evenly spaced allowed training positions;8192 fixed random pairs;8192 fixed source edges; parent quadrant crossings are a descriptive bridge proxy.',
            measures=['probability mass conservation','stationary-mode fraction and component-specific L1 residual',
                'centered effective covariance rank on frozen8192 sample','per-component and bottom-degree-decile behavior',
                'second-grouping JS-distance Spearman and normalized absolute disagreement',
                'time1/4/16 source-edge and quadrant-crossing signature distances'],
            interpretations='Targets may become nearly stationary or lose resolution before a student is trained. Target agreement alone cannot establish source retrieval or semantic utility. Small-component uncertainty is reported with population counts.'),
        stopping='Two fixed groupings and three times; no tuning. Invalid arithmetic or quantization stops this implementation. Valid but indistinct/unstable targets motivate one bounded new-identity diagnostic, not family rejection.',
        forecast=dict(gpu_hours=0,cpu_core_hours=1.5,hard_wall_seconds=1800,threads=4,memory_gib=24,
            storage_bytes=n*128*2*6,stored_arrays=6,sparse_multiply_accumulates=e*128*16*2,
            budget_limit='Full hard reservation charged before execution; no N-by-N full graph matrix.')))
    enqueue(spec('propagation-targets-v1',MODULE+'.propagation_targets',['run'],threads=4,
        memory=24,seconds=1800,disk=(n*128*2*6)/GIB+.1,outputs=[OUT],card='P3',
        experiment='BDS-P3-propagation-targets-v1',registration=REG,
        sources=[__file__,Path(__file__).with_name('common.py')]))


def groups(values,seed):
    x=np.asarray(values,np.uint64)^np.uint64(seed)
    with np.errstate(over='ignore'):
        x=x+np.uint64(0x9E3779B97F4A7C15)
        x=(x^(x>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
        x=(x^(x>>np.uint64(27)))*np.uint64(0x94D049BB133111EB)
        x=x^(x>>np.uint64(31))
    return (x%128).astype(np.int32)


def transition(w):
    from scipy.sparse import diags
    degree=np.asarray(w.sum(1)).ravel().astype(np.float64)
    inv=np.divide(1.,degree,out=np.zeros_like(degree),where=degree>0)
    p=diags(inv.astype(np.float32))@w
    p=p+diags((degree==0).astype(np.float32))
    return p.tocsr(),degree


def qualify():
    from scipy.sparse import csr_matrix
    rng=np.random.default_rng(2026102733);errors=[]
    for n in [4,512]:
        if n==4:w=np.array([[0,2,0,0],[2,0,3,0],[0,3,0,0],[0,0,0,0]],np.float32)
        else:
            w=(rng.random((n,n))<.01)*rng.random((n,n));w=(w+w.T).astype(np.float32);w[-1]=0;w[:,-1]=0
        p,_=transition(csr_matrix(w));dense=(np.eye(n)+p.toarray().astype(np.float64))*.5
        c=np.eye(128,dtype=np.float32)[groups(np.arange(n),31)];s=c.copy()
        for t in range(1,17):
            s=(s+p@s)*np.float32(.5)
            if t in [1,4,16]:errors.append(float(np.max(np.abs(s-np.linalg.matrix_power(dense,t)@c))))
    assert max(errors)<2e-6
    return dict(passed=True,max_abs_error=max(errors),oracles=[4,512])


def js_rows(a,b):
    a=np.asarray(a,np.float64);b=np.asarray(b,np.float64);m=(a+b)*.5
    with np.errstate(divide='ignore',invalid='ignore'):
        v=np.where(a>0,a*np.log(a/np.maximum(m,1e-300)),0)+np.where(b>0,b*np.log(b/np.maximum(m,1e-300)),0)
    return v.sum(1)*.5


def run():
    from scipy.sparse import csr_matrix
    from scipy.stats import spearmanr
    from threadpoolctl import threadpool_limits
    started=time.monotonic();r=read(REG);checked(r['source'])
    with threadpool_limits(limits=4):
        qualification=qualify();g=read(checked(r['graph']));roles=read(checked(r['roles']))
        positions=np.load(checked(g['parent_positions']));components=np.load(checked(g['components']))
        identity=np.load(checked(roles['arrays']['parent_train.components']))[positions]
        pr=read(ROOT/'registrations/pilot-substrate-v1.json')
        parent=np.load(checked(pr['parent_train_coordinates']),mmap_mode='r')[positions]
        with np.load(checked(g['edges'])) as e:
            w=csr_matrix((e['weights'],(e['sources'],e['targets'])),shape=(len(positions),len(positions)),dtype=np.float32)
        p,degree=transition(w);del w
        n=len(positions);sample=np.linspace(0,n-1,8192,dtype=np.int64)
        rng=np.random.default_rng(2026102734);pair_a=rng.integers(0,n,8192);pair_b=rng.integers(0,n,8192)
        ep=rng.integers(0,p.nnz,8192);es=np.searchsorted(p.indptr,ep,side='right')-1;ed=p.indices[ep]
        center=np.median(parent,axis=0);quad=(parent[:,0]>center[0]).astype(int)+2*(parent[:,1]>center[1])
        bridge=quad[es]!=quad[ed]
        rare_threshold=float(np.quantile(degree,.1));rare=degree[sample]<=rare_threshold
        FOLDER.mkdir(parents=True,exist_ok=False);artifacts=[];diagnostics=[];pair_distances={}
        counts=np.bincount(components);component_info=[]
        for c,count in enumerate(counts):
            component_info.append(dict(component=c,rows=int(count),sample_rows=int(np.sum(components[sample]==c)),
                stationary_degree_mass=float(degree[components==c].sum())))
        for seed in r['landmarks']['seeds']:
            group=groups(identity,seed);s=np.eye(128,dtype=np.float32)[group]
            stationary=np.zeros((len(counts),128),np.float64)
            for c in range(len(counts)):
                keep=components==c;mass=degree[keep]
                if mass.sum()==0:mass=np.ones(keep.sum(),np.float64)
                stationary[c]=np.bincount(group[keep],weights=mass,minlength=128)/mass.sum()
            for t in range(1,17):
                tick=time.monotonic();next_s=p@s
                next_s+=s;next_s*=np.float32(.5);s=next_s
                if t not in r['times']:continue
                assert np.isfinite(s).all() and s.min()>=0
                mass_error=float(np.max(np.abs(s.sum(1,dtype=np.float64)-1)))
                assert mass_error<=2e-5
                path=FOLDER/f'groups{seed}-t{t}.f16.npy'
                mm=np.lib.format.open_memmap(path,mode='w+',dtype=np.float16,shape=s.shape)
                quant=0.
                for begin in range(0,n,16384):
                    end=min(begin+16384,n);mm[begin:end]=s[begin:end]
                    quant=max(quant,float(np.abs(mm[begin:end].astype(np.float32)-s[begin:end]).sum(1).max()))
                mm.flush();del mm;assert quant<=.001
                centered=s[sample].astype(np.float64)-stationary[components[sample]]
                eig=np.linalg.eigvalsh(centered.T@centered/len(sample));eig=np.maximum(eig,0)
                effective=float(eig.sum()**2/max(float(eig@eig),1e-300))
                residual=np.abs(centered).sum(1)
                pd=js_rows(s[pair_a],s[pair_b]);pair_distances[(seed,t)]=pd
                edge=js_rows(s[es],s[ed])
                statnorm=np.sum(stationary[components[sample]]**2,axis=1)
                total=np.sum(s[sample].astype(np.float64)**2,axis=1)
                entry=dict(seed=seed,time=t,max_row_mass_error=mass_error,max_fp16_row_l1_error=quant,
                    centered_effective_rank=effective,stationary_energy_ratio_median=float(np.median(statnorm/np.maximum(total,1e-300))),
                    stationary_l1_quantiles=np.quantile(residual,[0,.1,.5,.9,1]).tolist(),
                    bottom_degree_decile_stationary_l1_mean=float(np.mean(residual[rare])),
                    all_sample_stationary_l1_mean=float(np.mean(residual)),
                    pair_js_quantiles=np.quantile(pd,[0,.1,.5,.9,1]).tolist(),
                    source_edge_js_quantiles=np.quantile(edge,[0,.1,.5,.9,1]).tolist(),
                    crossing_edge_js_mean=float(np.mean(edge[bridge])),noncrossing_edge_js_mean=float(np.mean(edge[~bridge])),
                    crossing_edge_count=int(bridge.sum()),step_wall_seconds=time.monotonic()-tick)
                diagnostics.append(entry);artifacts.append(dict(seed=seed,time=t,signature=bind(path)))
                print(json.dumps(entry),flush=True)
            del s
        sensitivity=[]
        for t in r['times']:
            a=pair_distances[(r['landmarks']['seeds'][0],t)];b=pair_distances[(r['landmarks']['seeds'][1],t)]
            sensitivity.append(dict(time=t,pairs=len(a),spearman=float(spearmanr(a,b).statistic),
                mean_absolute_disagreement=float(np.mean(np.abs(a-b))),
                relative_mean_absolute_disagreement=float(np.mean(np.abs(a-b))/max(np.mean((a+b)/2),1e-12))))
        immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),
            qualification=qualification,artifacts=artifacts,diagnostics=diagnostics,grouping_sensitivity=sensitivity,
            component_populations=component_info,rare_degree_threshold=rare_threshold,
            decisions=dict(validity='Training graph only; source family exclusion preserved; row probability and small-oracle checks passed.',
                mechanism='Time and grouping sensitivity describe this approximate transition-signature target.',
                utility='Student original-space recovery and held-out teacher agreement are not yet assessed.',promotion='not_assessed'),
            elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
