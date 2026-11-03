"""Check the frozen final assessment before invoking an unchanged source engine."""
import argparse
import importlib
import os
from pathlib import Path
from common import H, read, write, sha

ENGINES={'main_source':'fresh_validation_source','wide_source':'fresh_wide_source',
         'retained_native':'fresh_incumbent_native','retained_source':'fresh_incumbent_source'}


def run(kind,intent_name):
    from fresh_final_assessment import opening_check
    path=H/intent_name; intent=read(path); assert intent['mode']=='fresh'
    if kind=='main_source': main_name=intent_name
    elif kind=='wide_source':
        descriptor=intent['main_intent']; p=Path(descriptor['path'])
        assert p.parent==H and sha(p)==descriptor['sha256']; main_name=p.name
    else: main_name=intent['base_intent_name']
    w,assessment,check=opening_check(main_name)
    if kind=='wide_source': assert assessment['blocks']['wide']['intent_name']==intent_name
    if kind.startswith('retained_'): assert assessment['blocks']['retained']['intent_name']==intent_name
    module=ENGINES[kind]; engine_path=Path(__file__).parent/(module+'.py')
    block=w.contract['wide_reference_comparison'] if kind=='wide_source' else w.contract
    assert block['implementation_bindings'][str(engine_path)]==sha(engine_path)
    out=Path(os.environ['TRANSFER_OUT']); gate=out/'final-assessment-design-check.json'
    assert not gate.exists()
    check.update(engine=module,engine_sha256=sha(engine_path),engine_intent_sha256=sha(path))
    write(gate,check)
    importlib.import_module(module).run(intent_name)
    summary=read(out/'summary.json')
    assert summary['mode']=='fresh' and summary['intent_sha256']==sha(path)
    summary['final_assessment_check_sha256']=sha(gate)
    write(out/'summary.json',summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=sorted(ENGINES),required=True)
    p.add_argument('--intent-name',required=True);args=p.parse_args();run(args.kind,args.intent_name)
