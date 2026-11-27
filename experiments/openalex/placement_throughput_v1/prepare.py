"""Freeze the performance-only experiment after final placement selection is reviewed."""
import ast,subprocess
import benchmark_core as b


def run():
 assert not b.S.exists() and not b.CODE.exists()
 assert b.sha(b.INTENT)=='a1d4a7dc04891c1d80d28d102fe2368ac137e32fc29e68b673a8073946855c55'
 source=b.Path(__file__).parent
 selected_path=b.C/'partial-dose-extension-v1/post-completion-review-v1.json'
 selected=b.read(selected_path);assert selected['status']=='passed'
 assert selected['summary_sha256']==b.sha(b.C/'partial-dose-extension-v1/summary.json')
 assert b.read(b.C/'partial-dose-extension-v1/production-terminal.json')['status']=='complete'
 inputs=dict(b.read(b.pc.STUDY/'contract.json')['input_sha256'])
 inputs.update(b.read(b.INTENT)['input_sha256'])
 inputs[str(b.INTENT)]=b.sha(b.INTENT);inputs[str(selected_path)]=b.sha(selected_path)
 parents={}
 for d in [2,3]:
  pick=selected['selected_exploratory_development_maps'][str(d)]
  coordinates=b.Path(pick['coordinates']);assert b.sha(coordinates)==pick['coordinate_sha256']
  steps=int(pick['key'].split('-i')[1]);assert steps in ([50,100,150] if d==2 else [10,20,30])
  study=coordinates.parents[2];state=study/'fits'/f'{d}d'/f'i{steps:05d}.npz'
  receipt=b.read(coordinates.parent/'complete.json')
  assert receipt['coordinate_sha256']==pick['coordinate_sha256'] and receipt['partial_state_sha256']==b.sha(state)
  parents[str(d)]={'updates':steps,'state':str(state),'state_sha256':b.sha(state),
    'coordinates':str(coordinates),'coordinate_sha256':b.sha(coordinates),'selected_key':pick['key']}
  for p in [state,coordinates,coordinates.parent/'complete.json']:inputs[str(p)]=b.sha(p)
 for fn,h in b.read(b.pc.STUDY/'affinities/complete.json')['files'].items():inputs[str(b.pc.STUDY/'affinities'/fn)]=h
 inputs[str(b.pc.STUDY/'affinities/complete.json')]=b.sha(b.pc.STUDY/'affinities/complete.json')
 inputs[str(b.pc.STUDY/'qualification-first.json')]=b.sha(b.pc.STUDY/'qualification-first.json')
 for p,h in inputs.items():assert b.sha(p)==h,p
 dependencies=dict(b.read(b.pc.STUDY/'contract.json')['dependencies'])
 for p in [b.PARENT_CODE,b.C/'nce-kernel-noise-training-code-v1']:dependencies[str(p)]=b.sha(p/'manifest.json')
 for folder,h in dependencies.items():
  folder=b.Path(folder);assert b.sha(folder/'manifest.json')==h
  for fn,v in b.read(folder/'manifest.json').items():assert b.sha(folder/fn)==v
 for p in source.glob('*.py'):ast.parse(p.read_text())
 smoke=subprocess.run([str(b.C/'tsne-env/bin/python'),'-c',
   'import benchmark_core,worker,watch; assert benchmark_core.ORDER==[4,8,8,4]; assert str(benchmark_core.pc.Path(benchmark_core.pc.__file__).parent)==str(benchmark_core.PARENT_CODE)'],
   cwd=source,env=dict(b.os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='2'),
   capture_output=True,text=True,timeout=60)
 assert smoke.returncode==0,smoke.stderr
 timing=b.read(b.C/'partial-dose-extension-v1/qualification-first.json')
 raw=sum(v['seconds_four_updates'] for v in timing['dimensions'].values())*5
 forecast=1.5*raw+300
 assert b.time.time()+forecast<1792282227
 b.CODE.mkdir();b.S.mkdir()
 for p in source.glob('*.py'):b.shutil.copy2(p,b.CODE/p.name)
 b.write(b.CODE/'manifest.json',{p.name:b.sha(p) for p in sorted(b.CODE.glob('*.py'))})
 b.write(b.S/'contract.json',{'status':'registered_before_performance_measurement','utc':b.now(),
   'intent_sha256':b.sha(b.INTENT),'intent':b.read(b.INTENT),'parents':parents,'input_sha256':inputs,
   'dependencies':dependencies,'thread_order':b.ORDER,'raw_all4thread_forecast_seconds':raw,
   'forecast_with50percent_margin_plus300':forecast,'additional_storage_plan_gib':1,
   'maximum_whole_seconds':1800,'deadline_timestamp':1792282227,
   'quality_selection_changed':False,'final_test_queries_used':False})
 b.write(b.S/'execution.json',{'contract_sha256':b.sha(b.S/'contract.json'),'manifest_sha256':b.sha(b.CODE/'manifest.json')})
 print(b.json.dumps({'execution':b.read(b.S/'execution.json'),'parents':parents,'forecast_seconds':forecast}))

if __name__=='__main__':run()
