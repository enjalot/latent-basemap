"""One fresh process per interleaved thread-count measurement."""
import argparse,gc,signal,traceback
from threadpoolctl import threadpool_limits
import benchmark_core as b


def run(index,threads):
 b.guard();plan=b.qualify(True);assert threads==b.ORDER[index]
 out=b.S/f'run-{index}';out.mkdir()
 started=b.time.monotonic();matrix=b.pc.probabilities();records={}
 for d in [2,3]:
  b.guard();tick=b.time.monotonic()
  parent=plan['parents'][str(d)];state=b.Path(parent['state'])
  assert b.sha(state)==parent['state_sha256']
  reference,shift,center,scale,_=b.pc.frame(d,1)
  expected_frame=b.read(b.pc.STUDY/'qualification-first.json')['dimensions'][str(d)]
  assert b.pc.array_sha(reference)==expected_frame['fixed_reference_sha256']
  partial,steps=b.pc.restore(state,reference,matrix)
  assert steps==parent['updates'] and partial.shape==(2005000,d)
  before=b.exported(partial,shift,center,scale,d)
  b.np.testing.assert_array_equal(before,b.np.load(parent['coordinates'],mmap_mode='r'))
  setup=b.time.monotonic()-tick
  b.write(b.S/'progress.json',{'utc':b.now(),'status':'timing','run':index,'CPU_threads':threads,'dimension':d,'pid':b.os.getpid()})
  tick=b.time.monotonic()
  partial.optimize(5,exaggeration=1,learning_rate=.1,momentum=.8,max_grad_norm=.25,max_step_norm=None,
                   inplace=True,propagate_exception=True,n_jobs=threads)
  elapsed=b.time.monotonic()-tick;b.guard()
  assert b.pc.array_sha(reference)==expected_frame['fixed_reference_sha256']
  output=b.exported(partial,shift,center,scale,d)
  arrays={'coordinates':b.np.asarray(partial),'gains':partial.optimizer.gains,'update':partial.optimizer.update}
  assert all(b.np.isfinite(a).all() for a in arrays.values())
  baseline=b.S/f'baseline-{d}d.npz';baseline_map=b.S/f'baseline-{d}d.f32.npy'
  if index==0:
   with baseline.open('xb') as f:b.np.savez(f,**arrays)
   b.np.save(baseline_map,output)
  comparison={}
  with b.np.load(baseline,allow_pickle=False) as expected:
   for name,value in arrays.items():
    e=expected[name];assert e.shape==value.shape and e.dtype==value.dtype
    comparison[name]={'bit_exact':bool(b.np.array_equal(value,e)),'maximum_absolute_error':float(b.np.max(b.np.abs(value-e)))}
  expected_map=b.np.load(baseline_map,mmap_mode='r');changed=b.np.any(output!=expected_map,axis=1)
  comparison['FP32_map']={'bit_exact':bool(not b.np.any(changed)),'changed_rows':int(changed.sum()),
     'maximum_absolute_error':float(b.np.max(b.np.abs(output.astype(b.np.float64)-expected_map)))}
  assert b.sha(state)==parent['state_sha256'] and b.sha(parent['coordinates'])==parent['coordinate_sha256']
  records[str(d)]={'status':'complete','utc':b.now(),'dimension':d,'CPU_threads':threads,'rows':len(partial),
    'parent_updates':steps,'discarded_additional_updates':5,'setup_and_parent_replay_seconds':setup,
    'five_update_seconds_including_final_error_evaluation':elapsed,'seconds_per_update':elapsed/5,
    'comparison_to_first4thread_measurement':comparison,
    'output_array_sha256':{k:b.pc.array_sha(v) for k,v in arrays.items()},'FP32_map_array_sha256':b.pc.array_sha(output),
    'parent_unchanged':True,'fixed_reference_unchanged':True,'quality_recomputed':False}
  b.write(out/f'{d}d.json',records[str(d)])
  del partial,reference,output,before,arrays,expected_map,changed;gc.collect()
 for fn,h in b.read(b.pc.STUDY/'affinities/complete.json')['files'].items():assert b.sha(b.pc.STUDY/'affinities'/fn)==h
 b.write(out/'complete.json',{'status':'complete','utc':b.now(),'index':index,'CPU_threads':threads,'dimensions':records,
    'seconds':b.time.monotonic()-started,'peak_RSS_bytes':b.resource.getrusage(b.resource.RUSAGE_SELF).ru_maxrss*1024,
    'all_benchmark_updates_discarded':True,'quality_selection_changed':False,'final_test_queries_used':False})


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
 def stop(*unused):raise InterruptedError('Own throughput benchmark stopped')
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 try:
  with threadpool_limits(limits=a.threads):run(a.index,a.threads)
 except BaseException:
  b.write(b.S/f'run-{a.index}-failure.json',{'status':'incomplete','utc':b.now(),'traceback':traceback.format_exc()});raise
