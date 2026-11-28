"""Bind training-only targets, heldout regression probes and fixed controls."""
import ast
import importlib.util
import subprocess
from common import *
from totalcap import totalcap,scalar_cap

def run():
    guard();assert not STUDY.exists() and not CODE.exists()
    source=Path(__file__).parent
    for path in source.glob('*.py'):ast.parse(path.read_text())
    for name,binding in read(source/'parent-source-provenance.json').items():
        assert sha256(source/name)==binding['sha256']==sha256(binding['source'])
    needed=[GRAPH/n for n in ['anchor-vectors.f32.npy','neighbors.u32.npy','cosine-distance.f32.npy','complete.json']]
    roles=ROOT/'training/uniform-2000000/graph/store_rows.u32.npy';needed.append(roles)
    ids=np.load(roles);assert ids.shape==(N,) and ids.min()>=260000 and len(np.unique(ids))==N
    for d in [2,3]:
        p=teacher_paths(d);needed+=list(p.values())
        assert sha256(p['refined'])==read(p['receipt'])['coordinate_sha256']
        assert read(p['receipt'])['status']=='complete'
        leader=C/('affine-bounded-v1' if d==2 else 'affine-totalcap-3d200-v1')
        assert read(leader/'result-audit.json')['status']=='passed';needed += [leader/'result-audit.json',leader/'summary.json']
    prior=Path('/home/enjalot/code/latent-labs/logs/process/2026-09-08_efficiency-tranche2-corrected.md')
    needed.append(prior)
    inputs={str(p):sha256(p) for p in needed}
    STUDY.mkdir()
    random=np.random.default_rng(2026101816);held=np.sort(random.choice(N,100000,replace=False)).astype(np.uint32)
    allowed=np.ones(N,bool);allowed[held]=False;fit=np.flatnonzero(allowed).astype(np.uint32)
    monitor=random.choice(fit,8192,replace=False).astype(np.uint32)
    witness=random.choice(held,1024,replace=False).astype(np.uint32)
    for name,value in [('fit-ids.u32.npy',fit),('heldout-ids.u32.npy',held),('monitor-fit-ids.u32.npy',monitor),('witness-ids.u32.npy',witness)]:np.save(STUDY/name,value)
    nn=np.load(GRAPH/'neighbors.u32.npy',mmap_mode='r');distance=np.load(GRAPH/'cosine-distance.f32.npy',mmap_mode='r')
    assert nn.shape==distance.shape==(N,300)
    chosen=[];cosines=[]
    for q in witness:
        row=nn[q];valid=allowed[row] & (row!=q);positions=np.flatnonzero(valid)[:30]
        assert len(positions)==30 and len(np.unique(row[positions]))==30
        chosen.append(row[positions]);cosines.append(1-distance[q,positions])
    chosen=np.array(chosen,np.uint32);cosines=np.array(cosines,np.float32)
    np.save(STUDY/'witness-neighbors.u32.npy',chosen);np.save(STUDY/'witness-cosine.f32.npy',cosines)
    assert allowed[chosen].all() and np.intersect1d(chosen.ravel(),held).size==0
    for d in [2,3]:
        guard();native,motion=teacher(d)
        proposed=(native.astype(np.float64)+motion).astype(np.float32)
        capped,active=totalcap(native,proposed)
        target=(capped.astype(np.float64)-native).astype(np.float32)
        np.save(STUDY/f'target-delta-{d}d.f32.npy',target)
        probes=np.unique(np.r_[[0,1999999],witness[:16],np.argsort(np.linalg.norm(motion,axis=1))[-16:]])
        np.testing.assert_array_equal(scalar_cap(native[probes],proposed[probes]),capped[probes])
        spec=importlib.util.spec_from_file_location(f'affine{d}',source/f'affine{d}.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        affine,_=module.affine_displacement(native[witness],native,motion,chosen,cosines,.1)
        affine,_=totalcap(native[witness],affine)
        affine_scalar=module.scalar_lstsq(native[witness[:16]],native,motion,chosen[:16],cosines[:16],.1)
        affine_scalar=scalar_cap(native[witness[:16]],affine_scalar)
        np.testing.assert_allclose(affine[:16],affine_scalar,atol=2e-6,rtol=1e-7)
        weights=np.exp((cosines.astype(np.float64)-cosines.max(axis=1,keepdims=True))/.05);weights/=weights.sum(axis=1,keepdims=True)
        translation=(native[witness].astype(np.float64)+(weights[:,:,None]*motion[chosen]).sum(axis=1)).astype(np.float32)
        translation,_=totalcap(native[witness],translation)
        center=target[fit].astype(np.float64).mean(axis=0)
        prediction={'constant':np.broadcast_to(center,(len(witness),d)).copy(),
            'translation':translation.astype(np.float64)-native[witness], 'affine':affine.astype(np.float64)-native[witness]}
        baseline={'dimension':d,'teacher_updates':50 if d==2 else 200,'zero_heldout_MSE':float(np.mean(target[held].astype(np.float64)**2)),
            'constant_fit_mean':center.tolist(),'constant_fit_mean_heldout_MSE':float(np.mean((target[held]-center)**2)),
            'teacher_clipped_anchor_count':int(active.sum()),'maximum_target_norm':float(np.linalg.norm(target.astype(np.float64),axis=1).max()),
            'source_control_witness_rows':1024,'source_control_neighbors':30,'all_source_control_neighbors_exclude_regression_heldout':True,
            'independent_scalar_geometry_passed':True,'witness_MSE':{},'files':{},
            'evaluation_scope':'Training teacher rows held out only from regression; no development or final map evaluation.'}
        for key,value in prediction.items():
            out=STUDY/f'witness-{key}-{d}d.f64.npy';np.save(out,value);baseline['files'][out.name]=sha256(out)
            baseline['witness_MSE'][key]=float(np.mean((value-target[witness])**2))
        write_json(STUDY/f'baseline-{d}d.json',baseline)
    for p in STUDY.iterdir():
        if p.is_file():inputs[str(p)]=sha256(p)
    result=subprocess.run(['/home/enjalot/code/latent-basemap/.venv/bin/python','-c','import common,model,worker,watch'],
        cwd=source,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'),capture_output=True,text=True,timeout=90)
    assert result.returncode==0,result.stderr
    CODE.mkdir()
    for p in source.iterdir():
        if p.is_file() and p.suffix in ['.py','.json','.patch']:shutil.copy2(p,CODE/p.name)
    write_json(CODE/'manifest.json',{p.name:sha256(p) for p in sorted(CODE.iterdir())})
    plan={'status':'registered_before_regression','registered_utc':now(),'scope':'Training-only feasibility, not map-quality promotion.',
        'hypothesis':'Predict bounded small native-to-short-tSNE movements instead of regressing an entire unrelated layout.',
        'prior_negative':'Corrected September8 DINO fixed-teacher deployed B2000 .5825 versus direct .8596; alternating .4391. Different dataset,teacher and correction parameterization; not ignored or treated as universal.',
        'teacher_anchors':N,'teacher_updates':{'2':50,'3':200},'target':'Native-frame anchor displacement with final5-unit clipping; original teacher arrays unchanged.',
        'regression_fit_rows':1900000,'regression_heldout_rows':100000,'fit_monitor_rows':8192,'source_control_witnesses':1024,
        'split_seed':2026101816,'heldout_caveat':'Held out from regression, not from construction of the teacher layout. This does not estimate unseen map quality.',
        'input':'Original768D normalized FP32 source features, multiplied by sqrt768; no fitted preprocessing.',
        'architecture':'Independent per-dimension768-1024-512-256-d SiLU MLP; final layer initialized to zero.',
        'optimizer':'AdamW3e-4,betas.9/.999,eps1e-8,weight_decay.01,foreachFalse,fusedFalse; BF16autocast; FP32MSE; gradnormcap5.',
        'model_seeds':{'2':2026101819,'3':2026101820},'sampler_seeds':{'2':2026101919,'3':2026101920},
        'batch':4096,'successful_updates_each_dimension':2000,'checkpoints':[250,1000,2000],
        'qualification':'Zero-output identity,actual-input4 versus2+disk2 exact model/optimizer/sampler state; same-process reload only; FP32batch inference. Canary updates discarded.',
        'controls':'Zero,fit-mean,and source30 translation/affine+cap5. Source control neighbors exclude every regression-heldout row.',
        'feasibility_screen':'Final heldoutMSE<=.9 times fit-mean baseline,perdimension; record source-affine comparison and measured cost. A passed screen does not admit map scoring or further training.',
        'future10000_update_cost_forecast':'Perdimension elapsed2000 including monitor inference *5*1.5+300seconds; estimate only.',
        'CPU_threads':2,'RSS_limit_gib':16,'host_available_floor_gib':16,'disk_free_floor_gib':150,'GPU_whole_device_limit_bytes':30000000000,
        'additional_storage_plan_gib':2,'no_automatic_further_training':True,'final_test_queries_used':False,'input_sha256':inputs}
    write_json(STUDY/'contract.json',plan)
    write_json(STUDY/'execution.json',{'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')})
    write_json(STUDY/'preparation.json',{'status':'passed','completed_utc':now(),'training_roles_only':True,
        'source_controls_exclude_all_regression_heldout':True,'scalar_cap_and_affine_witnesses_passed':True,
        'CPU_imports_passed':True,'no_development_quality_read':True,'final_test_queries_used':False})
    print(read(STUDY/'execution.json'))

if __name__=='__main__':run()
