"""Own and reap four fixed CPU measurements under one nonrenewable window."""
import signal,subprocess,traceback
import benchmark_core as b
CHILD=None

def stop():
 if CHILD and CHILD.poll() is None:
  CHILD.terminate()
  try:CHILD.wait(timeout=10)
  except subprocess.TimeoutExpired:CHILD.kill();CHILD.wait(timeout=10)

def run():
 global CHILD
 started=b.time.monotonic();b.qualify();b.guard();records=[];peak=0
 for index,threads in enumerate(b.ORDER):
  b.guard()
  env=dict(b.os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS=str(threads),
    MKL_NUM_THREADS=str(threads),NUMEXPR_NUM_THREADS=str(threads),PYTHONDONTWRITEBYTECODE='1')
  with (b.S/f'run-{index}.log').open('x') as log:
   CHILD=subprocess.Popen(['nice','-n','10',str(b.C/'tsne-env/bin/python'),str(b.CODE/'worker.py'),'--index',str(index),'--threads',str(threads)],
    env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
   row={'pid':CHILD.pid,'start_ticks':b.Path(f'/proc/{CHILD.pid}/stat').read_text().rsplit(')',1)[1].split()[19],
      'utc':b.now(),'index':index,'CPU_threads':threads}
   b.write(b.S/f'run-{index}-launch.json',row)
   while CHILD.poll() is None:
    b.guard()
    path=b.Path(f'/proc/{CHILD.pid}/status')
    if path.exists():
     rss=max([int(x.split()[1])*1024 for x in path.read_text().splitlines() if x.startswith(('VmRSS:','VmHWM:'))] or [0])
     peak=max(peak,rss);assert rss<=12*2**30
    b.write(b.S/'resource-observation.json',{'utc':b.now(),'worker_pid':CHILD.pid,'run':index,'threads':threads,'peak_worker_RSS_bytes':peak})
    b.time.sleep(2)
   row['returncode']=CHILD.wait();assert row['returncode']==0
  assert b.read(b.S/f'run-{index}/complete.json')['status']=='complete'
  row['complete_sha256']=b.sha(b.S/f'run-{index}/complete.json');records.append(row)
 values={};exact=True
 for d in ['2','3']:
  times={str(n):[] for n in [4,8]};comparisons=[]
  for index,n in enumerate(b.ORDER):
   row=b.read(b.S/f'run-{index}/{d}d.json');times[str(n)].append(row['five_update_seconds_including_final_error_evaluation'])
   checks=row['comparison_to_first4thread_measurement'];same=all(v['bit_exact'] for v in checks.values());exact &= same
   comparisons.append({'run':index,'threads':n,'all_state_and_FP32_map_bit_exact':same,'details':checks})
  values[d]={'five_update_seconds_by_thread_count':times,'median_seconds_per_update':{n:float(b.np.median(v))/5 for n,v in times.items()},
    'median_8thread_speedup':float(b.np.median(times['4'])/b.np.median(times['8'])),
    'numerical_comparisons':comparisons}
 result={'status':'complete','utc':b.now(),'contract_sha256':b.sha(b.S/'contract.json'),'dimensions':values,
    'all_states_and_FP32_maps_bit_exact':bool(exact),'all_benchmark_updates_discarded':True,
    'measurement_limits':'Five further updates from the selected state; fixed-reference setup recorded separately. Repeated interleaved timings on this host; no full125M run measured.',
    'quality_selection_changed':False,'quality_recomputed':False,'full125M_projected':False,'final_test_queries_used':False}
 b.write(b.S/'summary.json',result)
 b.write(b.S/'terminal.json',{'status':'complete','utc':b.now(),'workers':records,'all_workers_exited':True,
    'summary_sha256':b.sha(b.S/'summary.json'),'seconds':b.time.monotonic()-started,'peak_worker_RSS_bytes':peak,
    'GPU_used':False,'final_test_queries_used':False})

if __name__=='__main__':
 def interrupt(*unused):raise InterruptedError('Own throughput controller stopped')
 signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
 try:run()
 except BaseException:
  stop();b.write(b.S/'terminal.json',{'status':'incomplete','utc':b.now(),'traceback':traceback.format_exc(),
    'all_started_workers_reaped':True,'partial_outputs_retained':True,'final_test_queries_used':False});raise
