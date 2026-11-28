"""Register improved graph construction after the fixed local-engine graph refusal."""
import ast
from common import *


def run():
    assert not STUDY.exists() and not CODE.exists()
    previous=C/'local-window-preflight-v1'
    assert read(previous/'terminal.json')['status']=='complete'
    assert read(previous/'complete.json')['sampled_graph_gate_passed'] is False
    for name in ['launch.json','worker-launch.json']:
        launch=read(previous/name);p=Path('/proc',str(launch['pid']),'stat')
        assert not p.exists() or p.read_text().rsplit(')',1)[1].split()[19]!=str(launch['start_ticks'])
    disk_guard(ROOT,4*2**30)
    assert memory_available()>=24*2**30
    needed=[previous/'contract.json',previous/'complete.json',previous/'terminal.json',
        COVERAGE/'training-coverage.json',COVERAGE/'independent-audit.json',SOURCE/'anchor-vectors.f32.npy',SOURCE/'complete.json',
        ROOT/'training/uniform-2000000/graph/store_rows.u32.npy']
    for d in [2,3]:needed.extend([COVERAGE/f'windows-{d}d.u32.npy',COVERAGE/f'centers-{d}d.f64.npy'])
    inputs={str(p):sha256(p) for p in needed}
    assert inputs[str(SOURCE/'anchor-vectors.f32.npy')]==read(SOURCE/'complete.json')['files']['anchor-vectors.f32.npy']
    for d in [2,3]:assert inputs[str(COVERAGE/f'windows-{d}d.u32.npy')]==read(COVERAGE/'training-coverage.json')['dimensions'][str(d)]['windows_sha256']
    source=Path(__file__).parent
    for p in source.glob('*.py'):ast.parse(p.read_text())
    CODE.mkdir();STUDY.mkdir()
    for p in source.iterdir():
        if p.is_file() and p.suffix in ['.py','.json','.patch']:shutil.copy2(p,CODE/p.name)
    write_json(CODE/'manifest.json',{p.name:sha256(p) for p in sorted(CODE.iterdir()) if p.is_file()})
    plan={'status':'registered','registered_utc':now(),
        'purpose':'Improve local-window source graph accuracy without weakening the fixed preflight graph gate; prepare all256 graphs only if the four fixed pilots pass measured resource/accuracy admission.',
        'training_anchors':2000000,'window_rows':47059,'dimensions':[2,3],'centers_per_dimension':128,
        'pilot_order':[[2,0],[2,64],[3,0],[3,64]],'remaining_order':'dimension2then3,ascending centerIDs,skip pilots',
        'CAGRA':'sqeuclidean normalizedFP32features,intermediate128,degree64,NNdescent20;searchitopk512,width8,64candidates,512queriesperbatch',
        'output':'self atcolumn0 plus14distinctnonself,FP32cosine rerank with norm correction; stableindex tiebreak; int32indices andFP32distances',
        'audit':'32fixedtrainingqueries ineachwindow,exactFP64cosine k14 with1e-12completeboundaryties; samepilotqueries asfailedCPUpreflight.',
        'per_window_gate':'mean>=.95,p10>=.9,distanceerror<2e-6; no adaptive parameter ladder.',
        'time_admission':'Firstfour measured windowtotal costs,max*252*1.5+120 mustfit remainder of fixed3600second graph window.',
        'rmm_allocation_limit_bytes':8000000000,'whole_device_limit_bytes':30000000000,
        'maximum_RSS_gib':12,'minimum_available_host_gib':16,'minimum_free_disk_gib':150,
        'additional_storage_plan_gib':4,'reservation_includes_graphs_and_possible_followup_fit_artifacts':True,
        'new_local_layout_fit_admitted':False,'no_development_quality_read':True,'final_test_queries_used':False,
        'input_sha256':inputs}
    write_json(STUDY/'contract.json',plan)
    write_json(STUDY/'execution.json',{'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')})
    write_json(STUDY/'window.json',{'created_utc':now(),'deadline_timestamp':min(time.time()+3600,1792283127-7200)})
    print(read(STUDY/'execution.json'))


if __name__=='__main__':run()
