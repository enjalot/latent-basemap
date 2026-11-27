"""Independent objective/gradient checks and exact coordinate optimizer replay."""
import torch
from coordinate_common import *
from coordinate_optimizer import make,labels_for,update,capture,restore,save,same,independent_pair_oracle
import native

def pair_checks():
    rng=np.random.default_rng(2026101794);records=[]
    for d in [2,3]:
        for case in ['repeated_and_self','clamps','actual_native_positions']:
            points=(rng.standard_normal((256,d))*2).astype(np.float32)
            if case=='actual_native_positions':
                points=np.array(np.load(paths(d)['native'],mmap_mode='r')[np.arange(256)*7813])
            source=rng.integers(0,len(points),256);target=rng.integers(0,len(points),256)
            target[:8]=source[:8]
            labels=np.r_[np.ones(96),np.zeros(160)].astype(np.float32)
            target[-8:]=source[-8:]
            if case=='clamps':
                points[0]=0;points[1]=1e-8;points[2]=1e8
                source[:4]=[0,0,0,0];target[:4]=[0,1,2,2];labels[:4]=[1,1,1,0]
            parameter=torch.nn.Parameter(torch.from_numpy(points.copy()))
            loss=native.loss_function(parameter[source],parameter[target],torch.from_numpy(labels));loss.backward()
            expected,gradient,weights=independent_pair_oracle(points[source],points[target],labels)
            accumulated=np.zeros_like(points,dtype=np.float64)
            np.add.at(accumulated,source,gradient);np.add.at(accumulated,target,-gradient)
            np.testing.assert_allclose(float(loss.detach()),expected,atol=8e-7,rtol=2e-6)
            np.testing.assert_allclose(parameter.grad.numpy(),accumulated,atol=2e-7,rtol=4e-5)
            # Reproduce detached fog membership independently in FP64.
            with torch.no_grad():
                left,right=parameter[source],parameter[target];ends=torch.cat([left,right])
                radius=torch.quantile(torch.linalg.vector_norm(ends-ends.mean(0),dim=1),.9)
                dist=torch.linalg.vector_norm(left-right,dim=1)
                actual=1+((torch.from_numpy(labels)<.5)&(dist>=.1*radius)&(dist<=.4*radius)).float()
            np.testing.assert_array_equal(actual.numpy(),weights)
            if case=='repeated_and_self':assert np.any(weights==2)
            # Central differences of the independent FP64 loss away from a boundary.
            if case=='repeated_and_self':
                left=points[source].astype(np.float64);right=points[target].astype(np.float64)
                numerical=[]
                for i,j in [(9,0),(101,d-1),(157,0)]:
                    plus=left.copy();minus=left.copy();plus[i,j]+=1e-5;minus[i,j]-=1e-5
                    lp,_,wp=independent_pair_oracle(plus,right,labels);lm,_,wm=independent_pair_oracle(minus,right,labels)
                    np.testing.assert_array_equal(wp,weights);np.testing.assert_array_equal(wm,weights)
                    numerical.append(abs((lp-lm)/2e-5-gradient[i,j]))
                assert max(numerical)<2e-8
            records.append({'dimension':d,'case':case,'loss_absolute_error':abs(float(loss.detach())-expected),
                'gradient_max_absolute_error':float(abs(parameter.grad.numpy()-accumulated).max()),
                'fog_weighted_pairs':int(np.sum(weights==2)),'duplicate_endpoint_scatter_gradient_passed':True})
    return records

def replay(initial,neighbors,dimension,folder,device,steps,check,binding):
    labels=labels_for(device);coord,opt=make(initial,device)
    gen=torch.Generator(device=device);gen.manual_seed(2026101795+dimension)
    start=capture(coord,opt,gen,0,binding)
    for _ in range(steps):check();update(coord,opt,neighbors,gen,labels)
    continuous=capture(coord,opt,gen,steps,binding)
    del coord,opt,gen
    coord,opt,gen=restore(start,device)
    for _ in range(steps//2):check();update(coord,opt,neighbors,gen,labels)
    middle=capture(coord,opt,gen,steps//2,binding)
    save(folder/'middle.pt',middle)
    loaded=torch.load(folder/'middle.pt',map_location='cpu',weights_only=False)
    assert same(loaded,middle)
    del coord,opt,gen
    coord,opt,gen=restore(loaded,device)
    for _ in range(steps//2):check();update(coord,opt,neighbors,gen,labels)
    resumed=capture(coord,opt,gen,steps,binding)
    assert same(continuous,resumed)
    assert same(loaded,middle) and same(start['coordinates'],torch.as_tensor(initial,dtype=torch.float32).cpu())
    assert all(int(x['step'])==steps for x in continuous['optimizer']['state'].values())
    for _ in range(3):
        expected=native.sample(neighbors,gen)
        # Check the next sampled batches against the saved continuous generator.
        other=torch.Generator(device=device);other.set_state(continuous['generator'])
        actual=native.sample(neighbors,other)
        assert all(torch.equal(a,b) for a,b in zip(expected,actual))
        continuous['generator']=other.get_state().cpu().clone()
    return {'dimension':dimension,'rows':len(initial),'steps':steps,'coordinates_optimizer_rng_disk_resume_exact':True,
        'optimizer_steps_checked':True,'next3_native_batches_exact':True,'middle_sha256':sha256(folder/'middle.pt')}

def run():
    started=time.monotonic();qualify();guard()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    if (STUDY/'cpu-qualification.json').exists():raise FileExistsError('Preserve CPU qualification')
    pairs=pair_checks();restarts=[]
    for d in [2,3]:
        folder=STUDY/f'cpu-checks/{d}d';folder.mkdir(parents=True,exist_ok=False)
        native_points=np.load(paths(d)['native'],mmap_mode='r');initial=np.array(native_points[np.arange(4096)*487])
        graph=torch.from_numpy(((np.arange(4096)[:,None]+np.arange(1,16)[None])%4096).astype(np.int64))
        restarts.append(replay(initial,graph,d,folder,'cpu',32,guard,{'qualification':'CPU_discarded'}))
    assert not torch.cuda.is_initialized()
    write_json(STUDY/'cpu-qualification.json',{'status':'passed','completed_utc':now(),
        'contract_sha256':sha256(STUDY/'contract.json'),'worker_sha256':sha256(Path(__file__)),
        'pair_loss_and_gradient_oracles':pairs,'restarts':restarts,'seconds':time.monotonic()-started,
        'native_loss_and_sampler_sha256':sha256(C/'priority-code-v1/native.py'),
        'all_qualification_updates_discarded':True,'new_quality_scores_computed':False,'GPU_used':False,'final_test_queries_used':False})

if __name__=='__main__':run()
