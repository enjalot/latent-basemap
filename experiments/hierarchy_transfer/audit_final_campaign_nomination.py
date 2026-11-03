"""Independent scalar reconstruction of the frozen cost ledger and joint design."""
import csv
import math
import os
from pathlib import Path
import time
from common import H, read, write, sha, now, guard
from fresh_final_assessment import opening_check
from fresh_wide_math import WideWorkflow


def run():
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);bindings={}
    def bind(p,digest=None):
        p=Path(p); value=sha(p)
        if digest is not None:assert digest==value,str(p)
        bindings[str(p)]=value
        return value
    def value_from_json(term):
        a=term['artifact'];bind(a['path'],a['sha256']);value=read(a['path'])
        for key in term['keys']:value=value[key]
        return None if value is None else float(value)
    def value_from_csv(term,column):
        a=term['artifact'];bind(a['path'],a['sha256'])
        rows=list(csv.DictReader(open(a['path'])))
        rows=[r for r in rows if all(r[k]==str(v) for k,v in term['where'].items())]
        assert len(rows)==1 and column in rows[0]
        return None if rows[0][column]=='' else float(rows[0][column])
    ledger=read(H/'final-fresh-lifecycle-evidence-v1.json');bind(H/'final-fresh-lifecycle-evidence-v1.json')
    for p,digest in ledger['bindings'].items():bind(p,digest)
    records=cells=unknown=0;counts={}
    for kind,cases in ledger['records'].items():
        for case,recipes in cases.items():
            for label,record in recipes.items():
                guard();records+=1
                assert set(record['values'])==set(record['derivations'])
                for metric,term in record['derivations'].items():
                    op=term['operation'];counts[op]=counts.get(op,0)+1
                    if op=='csv_cell':expected=value_from_csv(term,term['column'])
                    elif op=='json_number':expected=value_from_json(term)
                    elif op=='sum_csv_cells':expected=math.fsum(value_from_csv(term,c) for c in term['columns'])
                    elif op=='sum_json_numbers':expected=math.fsum(value_from_json(t) for t in term['terms'])
                    elif op=='unknown':assert term['reason'];expected=None
                    else:
                        assert op=='declared_recipe_arithmetic'
                        assert f"{term['name']}-{term['dimension']}d"==case and term['label']==label
                        nr={'main':262144,'wide':1048576,'retained':217782}[kind];assert term['references']==nr
                        if metric=='reference_coordinate_route_bytes':
                            stride=term['dimension']*4
                            expected=nr*(stride*2+1 if label=='backbone_fine15' else stride)
                        else:assert metric=='query_placement_passes' and label in ['large800','million200'];expected=1
                    actual=record['values'][metric]
                    if expected is None:assert actual is None;unknown+=1
                    else:assert actual is not None and abs(actual-expected)<=1e-10*max(1,abs(expected)),(kind,case,label,metric)
                    cells+=1
                for item in record['artifacts']:bind(item['path'],item['sha256'])
                for observation in record['nonadditive_historical_stage_observations'].values():
                    bind(observation['receipt_path'],observation['receipt_sha256'])
                    assert read(observation['receipt_path'])['seconds']==observation['seconds']
                    assert observation['additive_to_fit_or_placement_sum'] is False
    assert records==142
    # These production checks only bind metadata and old arrays, not reserved vectors.
    w,assessment,check=opening_check('final-fresh-main-intent-v1.json')
    wide=WideWorkflow('final-fresh-wide-intent-v1.json')
    assert wide.main.intent_sha==w.intent_sha
    assert check['coverage']=={'main':{'cases':16,'recipes':80,'candidates':40},
        'wide':{'cases':8,'recipes':48,'candidates':24},'retained':{'cases':2,'recipes':14,'candidates':12}}
    retained=read(H/'final-fresh-retained-intent-v1.json')
    bind(H/'final-fresh-retained-intent-v1.json',w.contract['incumbent_comparison']['companion_intent_sha256'])
    assert retained['base_intent_name']==w.intent_path.name and retained['mode']=='fresh'
    for reader in [w,wide.main]:
        for p,digest in reader.bindings.items():bind(p,digest)
    assert not any('validation-query-roles-v1' in Path(p).parts and Path(p).name=='query-vectors.f32.npy' for p in bindings)
    write(out/'bindings.json',bindings)
    write(out/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,
        'cost_records':records,'independent_cost_cells':cells,'explicit_unknown_cells':unknown,
        'derivation_counts':counts,'design_check':check,'wide_companion_metadata_checked':True,
        'retained_companion_metadata_checked':True,'reserved_vectors_or_source_truth_read':False,
        'fresh_quality_opened':False,'verified_bindings':len(bindings),'bindings_sha256':sha(out/'bindings.json'),
        'scope':'All frozen lifecycle derivations and production metadata gates checked before source execution. Existing qualified numerical engines unchanged. Source wrappers must still write their own pre-opening receipt.'})


if __name__=='__main__':run()
