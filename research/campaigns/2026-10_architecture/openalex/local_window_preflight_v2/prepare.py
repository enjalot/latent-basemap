"""Register the same four fits with completed immutable CAGRA pilot graphs."""
import ast
import difflib
from common import *


def run():
    assert not STUDY.exists() and not CODE.exists()
    old=C/'local-window-preflight-v1'
    assert read(old/'terminal.json')['status']=='complete'
    assert not read(old/'complete.json')['sampled_graph_gate_passed']
    for n in ['launch.json','worker-launch.json']:
        launch=read(old/n);p=Path('/proc',str(launch['pid']),'stat')
        assert not p.exists() or p.read_text().rsplit(')',1)[1].split()[19]!=str(launch['start_ticks'])
    graphs=C/'window-graph-v1'
    assert read(graphs/'remainder-admission.json')['status']=='admitted_after_four_fixed_graph_audits_and_timing'
    plan=read(old/'contract.json')
    assert sha(VENDOR/'manifest.json')==plan['vendor_manifest_sha256']
    inputs=dict(plan['input_sha256'])
    for path in [old/'complete.json',old/'terminal.json',graphs/'contract.json',graphs/'execution.json',graphs/'remainder-admission.json']:
        inputs[str(path)]=sha(path)
    for d,k in plan['fixed_windows']:
        folder=graphs/'graphs'/f'{d}d-c{k:03d}'
        receipt=read(folder/'complete.json')
        assert receipt['quality']['mean_exact_source_k14_recall']>=.95
        assert receipt['quality']['p10_exact_source_k14_recall']>=.9
        inputs[str(folder/'complete.json')]=sha(folder/'complete.json')
        for n,h in receipt['files'].items():
            assert sha(folder/n)==h;inputs[str(folder/n)]=h
    for path,digest in inputs.items():assert sha(path)==digest
    assert memory_available()>24*2**30 and shutil.disk_usage(C).free>151*2**30
    source=Path(__file__).parent;parent=C/'local-window-preflight-code-v1'
    for path in source.glob('*.py'):ast.parse(path.read_text())
    def function(path,name):
        return ast.dump(next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
    for name in ['parameters','similarity','alignment_fixture']:
        assert function(source/'local_math.py',name)==function(parent/'local_math.py',name)
    changed=['common.py','local_math.py','preflight.py','watch.py']
    (source/'graph-input-adaptation.patch').write_text(''.join(''.join(difflib.unified_diff((parent/n).read_text().splitlines(True),(source/n).read_text().splitlines(True),fromfile=str(parent/n),tofile=n)) for n in changed))
    CODE.mkdir();STUDY.mkdir()
    for p in source.iterdir():
        if p.is_file() and p.suffix in ['.py','.json','.patch']:shutil.copy2(p,CODE/p.name)
    write(CODE/'manifest.json',{p.name:sha(p) for p in sorted(CODE.iterdir()) if p.is_file()})
    plan.update({'registered_utc':now(),'purpose':'Same four training-window feasibility fits with supplied CAGRA graphs; unchanged graph quality/timing thresholds and optimizer/alignment parameters.',
        'parent_contract_sha256':sha(old/'contract.json'),'input_sha256':inputs,
        'graph_source':'Immutable completed pilot graphs; construction continues for other windows independently. No live checkpoint or unfinished graph array is consumed.',
        'source_contract_inputs_do_not_change_after_per_window_complete_receipt':True,
        'unchanged_parameters_alignment_AST_passed':True,'supplied_graph_arrays_must_remain_exact_after_fit':True,
        'additional_storage_plan_gib':0,'covered_by_window_graph_and_followup4GiB':True})
    write(STUDY/'contract.json',plan)
    write(STUDY/'execution.json',{'contract_sha256':sha(STUDY/'contract.json'),'manifest_sha256':sha(CODE/'manifest.json')})
    write(STUDY/'window.json',{'created_utc':now(),'deadline_timestamp':min(time.time()+1200,1792283127-600)})
    print(read(STUDY/'execution.json'))


if __name__=='__main__':run()
