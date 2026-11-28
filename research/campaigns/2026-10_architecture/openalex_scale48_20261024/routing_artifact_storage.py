"""Share completed routing arrays by exact bytes, preserving every artifact path."""
from .common import *
from . import bound_artifact_storage as previous
from . import physical_storage as physical
from .stage_benchmarks import job
from collections import defaultdict
import numpy as np
import tempfile
import sys

QUAL=ROOT/'reports/routing-artifact-storage-qualification-v1.json'
REG=ROOT/'registrations/routing-artifact-storage-v1.json'
OUT=ROOT/'reports/routing-artifact-sharing-v1.json'
FAMILIES=['bulk-window-routing','boundary-diffusion-routing','local-neighbor-routing','budgeted-tile-routing',
    'anchor-quadrant-routing','mixed-resolution-routing','priced-fine-routing','balanced-anchor-routing']


def candidates(root=ROOT):
    selected={}
    allowed=[root/'reports'/f for f in FAMILIES]+[root/'window-scores'/f for f in FAMILIES]
    for family in FAMILIES:
        paths=list((root/'reports'/family).glob('*/routes.json'))+list((root/'window-scores'/family).glob('*/*/summary.json'))
        for path in sorted(paths):
            b=bind(path);value=read(path);assert bind(path)==b
            if value.get('status')!='complete':continue
            # Never collect source inputs, metadata, models or an unfinished producer.
            data={k:value[k] for k in ['arms','index','solver'] if k in value} if path.name=='routes.json' else value['arrays']
            local={};previous.collect(data,b,local,root)
            for key,item in local.items():
                p=Path(key).resolve()
                assert any(p.is_relative_to(base.resolve()) for base in allowed),key
                if key in selected:assert selected[key]['array']==item['array']
                else:selected[key]=item
    return list(selected.values())


def grouped(found):
    groups=defaultdict(list)
    for row in found:groups[(row['array']['sha256'],row['array']['bytes'])].append(row)
    return [g for g in groups.values() if len({(v['identity']['device'],v['identity']['inode']) for v in g})>1]


def qualify():
    assert read(previous.QUAL)['source']==bind(previous.__file__)
    assert read(physical.QUAL)['source']==bind(physical.__file__)
    with tempfile.TemporaryDirectory(prefix='routing-sharing-qualification-',dir=ROOT/'data') as tmp:
        root=Path(tmp);folder=root/'reports'/FAMILIES[0]/'fixture';folder.mkdir(parents=True)
        a=folder/'loaded.npy';b=folder/'marked.npy';different=folder/'different.npy'
        values=np.arange(8192,dtype=np.int64)
        np.save(a,values);np.save(b,values);np.save(different,values+1)
        outside=root/'input.npy';np.save(outside,values)
        route=folder/'routes.json';immutable(route,dict(status='complete',arms=dict(a=bind(a),b=bind(b)),inputs=bind(outside)))
        pending=root/'reports'/FAMILIES[1]/'fixture';pending.mkdir(parents=True)
        immutable(pending/'routes.json',dict(status='running',arms=dict(v=bind(different))))
        score=root/'window-scores'/FAMILIES[0]/'fixture'/'arm';score.mkdir(parents=True)
        c=score/'recall.npy';np.save(c,values)
        immutable(score/'summary.json',dict(status='complete',arrays=dict(recall=bind(c))))
        found=candidates(root);assert {v['array']['path'] for v in found}=={str(a),str(b),str(c)}
        groups=grouped(found);assert len(groups)==1 and len(groups[0])==3
        old={p:bind(p) for p in [route,score/'summary.json',a,b,c,outside,different]}
        before=physical.allocation(root);saved=0
        for target in groups[0][1:]:saved+=physical.share_identical(groups[0][0]['array']['path'],target['array']['path'],groups[0][0]['array'])['unlinked_allocation_bytes']
        assert before['unique_allocated_bytes']-physical.allocation(root)['unique_allocated_bytes']==saved>0
        assert all(bind(p)==binding for p,binding in old.items())
        assert not grouped(candidates(root))
        for p in [a,b,c]:np.testing.assert_array_equal(np.load(p,mmap_mode='r'),values)
        bad=root/'reports'/FAMILIES[2]/'fixture';bad.mkdir(parents=True)
        immutable(bad/'routes.json',dict(status='complete',arms=dict(outside=bind(outside))))
        try:candidates(root)
        except AssertionError:pass
        else:raise AssertionError('Input-cache path accepted as routing output.')
    found=candidates();groups=grouped(found)
    immutable(QUAL,dict(status='passed',source=bind(__file__),collector=bind(previous.__file__),
        collector_qualification=bind(previous.QUAL),sharing=bind(physical.__file__),sharing_qualification=bind(physical.QUAL),
        only_complete_routing_output_fields_selected=True,input_fields_unfinished_producers_and_external_roots_excluded=True,
        physical_savings_exact_bytes_mmap_values_container_hashes_and_idempotence_verified=True,
        actual_candidate_paths=len(found),actual_distinct_byte_groups=len(groups),
        no_actual_artifact_mutation=True,completed_utc=now()))
    print('Routing artifact sharing qualified',len(found),'paths;',len(groups),'duplicate-byte groups.',flush=True)


def validate():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(__file__)
    for key in ['collector','collector_qualification','sharing','sharing_qualification']:assert bind(q[key]['path'])==q[key]
    if REG.exists():assert read(REG)['source']==bind(__file__) and read(REG)['qualification']==bind(QUAL)


def stage():
    validate()
    immutable(REG,dict(status='registered',source=bind(__file__),qualification=bind(QUAL),families=FAMILIES,
        policy='Only arrays>=16KiB from arms/index/solver of completed route receipts and arrays of completed window-score summaries. All paths must reside in the explicit campaign routing-output roots. Full SHA256, size, permissions, immutable container and inode checks precede atomic hardlink sharing. Source inputs, active outputs and external artifacts are excluded.',
        all_paths_bytes_and_numerical_results_preserved=True,resource_limits_unchanged=True,registered_utc=now()))
    job('routing-artifact-sharing-v1',[PYTHON,'-m',MODULE+'.routing_artifact_storage','run'],
        seconds=600,threads=1,memory=2,disk=.01,outputs=[OUT],dependencies=[REG,QUAL],priority=12)


def run():
    validate();found=candidates();groups=grouped(found);before=physical.allocation(ROOT)
    folder=ROOT/'reports/routing-artifact-sharing-v1';folder.mkdir(parents=True,exist_ok=True)
    outputs=[];saved=shared=0
    for group in groups:
        source=group[0];operations=[]
        for target in group[1:]:
            for item in [source,target]:assert bind(item['container']['path'])==item['container']
            result=physical.share_identical(source['array']['path'],target['array']['path'],source['array'])
            for item in [source,target]:assert bind(item['container']['path'])==item['container']
            saved+=result['unlinked_allocation_bytes'];shared+=result['status']=='shared'
            operations.append(dict(target=target,result=result))
        p=folder/f'{len(outputs):04d}.json';immutable(p,dict(source=source,operations=operations,completed_utc=now()));outputs.append(bind(p))
    immutable(OUT,dict(status='complete',registration=bind(REG),qualification=bind(QUAL),source=bind(__file__),
        candidate_count=len(found),group_reports=outputs,shared_paths=shared,unlinked_allocation_bytes=saved,
        before=before,after=physical.allocation(ROOT),every_path_and_content_hash_preserved=True,completed_utc=now()))
    print('Routing artifact sharing complete',shared,'paths;',saved/1024**3,'GiB released.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
