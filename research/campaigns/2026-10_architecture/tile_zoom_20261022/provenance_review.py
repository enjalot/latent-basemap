"""Close specifically inspected source-change flags; unknown changes fail closed."""
import ast
import sys
from .common import *

def functions(text):
    tree=ast.parse(text)
    return {n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}

def run(input_name,output_name):
    ip=ROOT/'reports'/input_name;report=read(ip);rows=[]
    for j in report['changed_dependency_jobs']:
        rp=ROOT/'jobs'/j['job']/'receipt.json';receipt=read(rp)
        a=read(receipt['source_snapshot_before']['path']);b=read(receipt['source_snapshot_after']['path'])
        state=read(rp.with_name('state.json'));argv=state['spec']['argv']
        details=[]
        for name in j['changed_potential_dependencies']:
            left=(Path(a['object_directory'])/a['files'][name]).read_text()
            right=(Path(b['object_directory'])/b['files'][name]).read_text()
            af,bf=functions(left),functions(right)
            changed={k for k in set(af)|set(bf) if af.get(k)!=bf.get(k)}
            if name.endswith('/features.py') and argv[2]=='experiments.tile_zoom_20261022.train':
                assert changed=={'training_features'} and not argv[5].startswith('reuse_')
                rationale='Only training_features finite-check blocking changed. This original ghost arm has feature_reuse=False and never imports/calls the feature branch; its full saved-model replay passed.'
                fp=ROOT/'fits'/f'{argv[3]}-{argv[4]}-N2-{argv[5]}-s{argv[6]}'/'fit_receipt.json'
                fit=read(fp);assert not fit['binding']['arm'].startswith('reuse_')
            elif name.endswith('/project.py') and argv[2]=='experiments.tile_zoom_20261022.score':
                assert changed=={'prepare_large'}
                for used in ('coordinates','array'):assert af[used]==bf[used]
                rationale='Only parent preparation gained an optional 3D branch, plus its __main__ invocation. Score imports unchanged coordinates/array helpers; it does not execute prepare_large or the module entrypoint.'
            elif name.endswith('/queue.py') and argv[2]=='experiments.tile_zoom_20261022.small_support' and argv[3]=='fuzzy':
                assert changed=={'run'}
                rationale='Only the dispatcher run loop changed. The fuzzy numerical worker does not invoke queue.run; its source support, graph and fuzzy-edge outputs are separately bound.'
            else:
                raise AssertionError(('unreviewed source change',j['job'],name,changed))
            details.append(dict(path=name,before_sha256=a['files'][name],after_sha256=b['files'][name],changed_definitions=sorted(changed),rationale=rationale,changes_affect_numerical_path=False))
        rows.append(dict(job=j['job'],receipt=bind(rp),review=details))
    out=ROOT/'reports'/output_name;assert not out.exists()
    write(out,dict(status='passed',provenance_report=bind(ip),reviewed_jobs=rows,
        all_flagged_changed_dependencies_reviewed=True,completed_utc=now()))
    print('source changes reviewed',len(rows))

if __name__=='__main__':run(*sys.argv[1:])
