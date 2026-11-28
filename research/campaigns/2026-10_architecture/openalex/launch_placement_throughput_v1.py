"""Admit CPU throughput measurements from fresh resources without unrelated GPU gates."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,shutil,subprocess,time
C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017');S=C/'placement-throughput-v1';CODE=C/'placement-throughput-code-v1'
def read(p):return json.loads(p.read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def new(p,j):
 with p.open('x') as f:json.dump(j,f,indent=2);f.write('\n')
def busy():
 a=[int(v) for v in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]]
 return sum(a)-a[3]-a[4]
def exited(j):
 p=Path(f'/proc/{j["pid"]}/stat')
 if not p.exists():return True
 a=p.read_text().rsplit(')',1)[1].split();return a[0]=='Z' or a[19]!=str(j['start_ticks'])

def run():
 assert not any((S/n).exists() for n in ['launch.json','decision.json','window.json','terminal.json'])
 plan,ex=read(S/'contract.json'),read(S/'execution.json')
 assert sha(S/'contract.json')==ex['contract_sha256'] and sha(CODE/'manifest.json')==ex['manifest_sha256']
 for folder,h in {str(CODE):ex['manifest_sha256'],**plan['dependencies']}.items():
  folder=Path(folder);assert sha(folder/'manifest.json')==h
  for fn,v in read(folder/'manifest.json').items():assert sha(folder/fn)==v
 source=C/'partial-dose-extension-v1';assert read(source/'production-terminal.json')['status']=='complete'
 assert exited(read(source/'production-controller-launch.json'))
 for row in read(source/'production-terminal.json')['workers']:assert exited(row)
 start=time.monotonic();before=busy();time.sleep(1);elapsed=time.monotonic()-start
 cores=(busy()-before)/os.sysconf('SC_CLK_TCK')/elapsed
 assert cores+8<=26,'Measured active CPU load plus8threads exceeds the26-core planning ceiling'
 free=shutil.disk_usage(C).free;assert free>=151*2**30
 available=int(next(v.split()[1] for v in Path('/proc/meminfo').read_text().splitlines() if v.startswith('MemAvailable:')))*1024
 assert available>=16*2**30
 current=time.time();deadline=min(current+1800,plan['deadline_timestamp'])
 assert current+plan['forecast_with50percent_margin_plus300']<deadline
 now=datetime.now(timezone.utc).isoformat()
 new(S/'window.json',{'utc':now,'deadline_timestamp':deadline,'original_absolute_deadline_timestamp':1792282227,'no_extension':True})
 new(S/'decision.json',{'status':'admit_performance_only_four_process_comparison','utc':now,**ex,
  'window_sha256':sha(S/'window.json'),'measured_active_CPU_cores':cores,'sample_seconds':elapsed,
  'maximum_benchmark_threads':8,'aggregate_planning_ceiling':26,'free_disk_bytes':free,'available_host_bytes':available,
  'selection_dependency_complete_and_processes_exited':True,'GPU_fit_and_scoring_not_blanket_gates':True,
  'source_sha256':sha(Path(__file__)),'quality_selection_changed':False,'final_test_queries_used':False})
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
 with (S/'controller.log').open('x') as log:
  child=subprocess.Popen(['nice','-n','10',str(C/'tsne-env/bin/python'),str(CODE/'watch.py')],
    stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,env=env,cwd=CODE)
 launch={'utc':datetime.now(timezone.utc).isoformat(),'pid':child.pid,'start_ticks':Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19],
   **ex,'decision_sha256':sha(S/'decision.json')}
 new(S/'launch.json',launch);print(json.dumps({'launch':launch,'forecast_seconds':plan['forecast_with50percent_margin_plus300'],'measured_busy_CPU_cores':cores}))

if __name__=='__main__':run()
