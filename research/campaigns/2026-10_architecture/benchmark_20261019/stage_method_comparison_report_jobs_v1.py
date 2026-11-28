"""Stage report-only scheduler drafts; this script never launches a job."""
import datetime as dt, hashlib, json
from pathlib import Path
ROOT=Path('/data2/latent-basemap-research/benchmark-20261019')
SPEC_DIR=ROOT/'jobs/specs'
OUT_DIR=ROOT/'reports/method-comparison/draft-inputs'
SPEC_DIR.mkdir(parents=True,exist_ok=True); OUT_DIR.mkdir(parents=True,exist_ok=True)
RUNNER=Path('/home/enjalot/code/latent-basemap/experiments/benchmark_20261019/run_method_comparison_report_v3.py')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
sets=[]
for p in sorted((ROOT/'reports/method-comparison/input-bundles-512k-v4').glob('*-512k-input-bundle-v1.json')):
    b=json.loads(p.read_text())
    sets.append((b['dataset_id'],512000 if False else 524288,p,['N2','U2-d','U2-n60']))
p=ROOT/'reports/method-comparison/input-bundles-2m-v1/openalex-denseon-2m-N2-U2-d-input-bundle-v1.json'
sets.append(('openalex-denseon',2000000,p,['N2','U2-d']))
rows=[]
for dataset,n,bundle_path,methods in sets:
    bundle=json.loads(bundle_path.read_text())
    if bundle.get('methods')!=methods:
        raise ValueError(f'wrong staged method set for {dataset}: {bundle.get("methods")}')
    digest=sha(bundle_path)
    bundle= bundle_path.resolve()
    output=OUT_DIR/f'{dataset}-{n//1000}k-method-comparison-report-v1.json'
    spec_id=f'{dataset}-{n//1000}k-method-comparison-report-v1'
    spec={
      'id':spec_id,
      'argv':['/home/enjalot/code/latent-basemap/.venv/bin/python','-m',
              'experiments.benchmark_20261019.run_method_comparison_report_v3',
              '--input-bundle',str(bundle),'--output',str(output)],
      'threads':2,'memory_gib':1,'seconds':600,'disk_gib':0.02,'gpu':False,'is_fit':False,
      'expected_outputs':[str(output)],'env':{}
    }
    spec_path=SPEC_DIR/f'{spec_id}.job.json'
    if spec_path.exists() or output.exists():
        raise FileExistsError(f'refusing to overwrite staged report input: {spec_path}')
    spec_path.write_text(json.dumps(spec,indent=2,sort_keys=True)+'\n')
    rows.append({'dataset_id':dataset,'training_rows':n,'methods':methods,
      'input_bundle':{'path':str(bundle),'sha256':digest},
      'scheduler_spec':{'path':str(spec_path),'sha256':sha(spec_path)},
      'expected_report':str(output),'status':'draft_not_launched'})
receipt={'schema':'benchmark-method-comparison-report-job-drafts-v1',
 'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
 'runner':{'path':str(RUNNER),'sha256':sha(RUNNER)},
 'adapter':{'path':'/home/enjalot/code/latent-basemap/experiments/benchmark_20261019/method_comparison_report_adapter_v3.py',
            'sha256':sha('/home/enjalot/code/latent-basemap/experiments/benchmark_20261019/method_comparison_report_adapter_v3.py')},
 'scope':'draft scheduler specs only; no numerical reports executed',
 'missing_512k_dataset':'openalex-denseon: no accepted six-panel 512K array-hash bundle found; its 2M N2/U2-d bundle is staged separately',
 'drafts':rows}
out=OUT_DIR/'method-comparison-report-job-drafts-v1.json'
out.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
print(out,sha(out))
for row in rows: print(row['dataset_id'],row['training_rows'],row['scheduler_spec']['path'],row['scheduler_spec']['sha256'])
