"""Canonical stable-ID metadata for fitted and fixed-target atlas profiles."""
from .common import *
from . import hierarchy_evaluate as evaluation, hierarchy_fixed_targets as fixed
from .jobs import spec, enqueue
from .scheduler_v3 import admission_lock, alive
from experiments.benchmark_20261019 import truth, metrics
from experiments.universality_capacity_20261028 import observed_training
import numpy as np
import sys

REG = ROOT/'registrations/hierarchy-score-id-execution-v3.json'
QUAL = ROOT/'reports/hierarchy-score-id-qualification-v3.json'
ORIGINAL_SUBTRUTH = evaluation.subtruth


def canonical_subtruth(value, positions, ids):
    # The metric's stable-ID contract is int64, independently of storage dtype.
    return ORIGINAL_SUBTRUTH(value, positions, np.asarray(ids, np.int64))


def qualify():
    rng = np.random.default_rng(301031)
    x = rng.normal(size=(576,19)).astype(np.float32)
    x /= np.linalg.norm(x,axis=1,keepdims=True)
    x[2] = x[1]
    ids32 = (np.arange(576)*7+1).astype(np.uint32)
    ids = ids32.astype(np.int64); qi32 = ids32[:16]
    tr = truth.build_truth(x[:16],x[:512],ids[:16],ids[:512],'cosine')
    rm = rng.normal(size=(576,2)); rm[:4] = 0; qm = rm[:16].copy()
    ix = np.array([3,1,7,0])
    broken = ORIGINAL_SUBTRUTH(tr,ix,qi32[ix])
    rejected = False
    try: metrics._validate_truth(broken,ids[ix],ids[:512])
    except ValueError: rejected = True
    assert rejected
    small = canonical_subtruth(tr,ix,qi32[ix])
    candidate = dict(small,reference_ids_sha256=truth.array_sha256(ids),
                     reference_ids_set_sha256=truth.array_sha256(np.sort(ids)))
    wrong = dict(candidate,reference_ids_set_sha256=truth.array_sha256(np.sort(ids32)))
    rejected_fixed = False
    try: metrics._validate_truth(wrong,ids[ix],ids)
    except ValueError: rejected_fixed = True
    assert rejected_fixed
    zero = np.zeros(576,np.int64)
    a = evaluation.measured_score(qm[ix],rm[:512],qi32[ix],ids32[:512],small,zero[ix],zero[:512],False)
    b = evaluation.measured_score(qm[ix],rm,qi32[ix],ids32,candidate,zero[ix],zero,False)
    oracle = metrics.score_exact(qm[ix],rm,qi32[ix],ids32,candidate,scaled_fractions=(.0001,.001,.01))
    for key in ['recall','coverage','rank_strictly_closer','rank_tie_count','map_top15_reference_positions']:
        assert np.array_equal(b[key],oracle[key]),key
    for key in ['offsets','ids','weights','cutoff','eligible_counts']:
        assert np.array_equal(small[key],candidate[key]),key
    assert np.array_equal(a['coverage'],b['coverage'])
    assert np.all(b['rank_strictly_closer']>=a['rank_strictly_closer'])
    assert np.all(b['rank_tie_count']>=a['rank_tie_count'])
    assert np.all(b['recall'][:,:3]<=a['recall'][:,:3]+1e-12)
    immutable(QUAL,dict(status='passed',source=bind(__file__),completed_utc=now(),
        uint32_query_hash_failure_reproduced=True,uint32_reference_hash_failure_reproduced=True,
        canonical_int64_subset_and_candidate_hashes_pass=True,
        full_source_targets_ties_and_weights_unchanged=True,dense_rank_oracle_exact=True,
        fixed_target_coverage_and_competition_monotonicity=True,
        qualification_scope='Independent synthetic source/map ties, self exclusion, uint32 storage IDs, reordered subset queries and additional candidate references. No scientific outcome or tolerance changed.'))


def register():
    q = read(QUAL); assert q['status']=='passed' and q['source']==bind(__file__)
    parents = [evaluation.atlas.REG,fixed.REG]
    sources = [__file__,evaluation.__file__,fixed.__file__]
    for p in parents:
        sources += [b['path'] for b in read(p)['sources']]
    sources = list(dict.fromkeys(sources))
    candidates = []
    for ds in ('monet','openalex'):
        candidates += ['16-atlas-score-'+ds+'-fitted-'+m for m in ['root_all','root_window','local_window']]
        candidates += ['18-atlas-fixed-score-'+ds+'-'+m for m in evaluation.MODELS]
    with admission_lock(ROOT):
        for name in candidates:
            folder=ROOT/'jobs'/name
            if (folder/'state.json').exists():
                s=read(folder/'state.json')
                assert not (s.get('status')=='running' and (alive(s.get('controller',{})) or alive(s.get('child',{})))),name
            if (folder/'receipt.json').exists():assert read(folder/'receipt.json')['status']=='failed'
        immutable(REG,dict(status='registered',experiment_id='UC-B2-H1-score-ID-execution-v3',
            created_utc=now(),parents=[bind(p) for p in parents],qualification=bind(QUAL),sources=[bind(p) for p in sources],
            cause='Stored training/reference IDs are uint32. The scoring validator uses canonical int64 hashes. Original fitted subtruth and fixed-candidate rebinding used storage-dtype hashes and were correctly rejected before outcomes.',
            repair='Canonical int64 hashes for query subsets. New fixed-target metadata aliases retain every original target array byte and bind the expanded candidate ID set in int64; original manifests remain unchanged. Process-local loader/output attribution uses that new manifest. Current-target profiles already use int64 query hashes and qualified GPU truth; they remain unchanged.',
            invariants='Exact numeric stable IDs, full source ties/weights/cutoffs, source target population, candidate population, coordinates, ranks, gates and timing bounds unchanged. Parent full-query/reference identities are verified before subset creation. No regenerated targets or changed scientific hypothesis.',
            forecast=dict(prepare_jobs=2,prepare_seconds=30,prepare_memory_gib=1,prepare_disk_gib=.001,
                          score_successors=16,score_bounds='Each retains its original300second, CPU, RAM and disk bound. Failed attempts remain charged; actual successor admission shares the existing campaign ceilings.'),
            stopping='One execution repair per affected cell; a further failure needs new review. Original failures and numerical sources remain immutable.'))
        for ds in ('monet','openalex'):
            folder=evaluation.atlas.directory(ds)
            j=spec('18-atlas-fixed-ID-prepare-'+ds+'-v3',MODULE+'.hierarchy_score_ids_v3',['prepare',ds],
                threads=1,memory=1,seconds=30,disk=.001,outputs=[folder/'fixed-source-truth-id-v3.json'],
                card='U8',experiment='UC-B2-H1-score-ID-execution-v3',registration=REG,sources=sources)
            enqueue(j,[dict(path=str(folder/'fixed-source-truth.json'),status='complete')])
        for name in candidates:
            path=ROOT/'queue'/(name+'.json');item=read(path);old=read(checked(item['spec']))
            target=old['argv'][2];args=old['argv'][3:];ds=args[1]
            kind='fixed' if target==MODULE+'.hierarchy_fixed_targets' else 'fitted'
            assert args[0]=='score' and target in [MODULE+'.hierarchy_fixed_targets',MODULE+'.hierarchy_evaluate']
            deps=list(item['dependencies'])
            if kind=='fixed':deps.append(dict(path=str(evaluation.atlas.directory(ds)/'fixed-source-truth-id-v3.json'),status='complete'))
            os.replace(path,ROOT/'retired-queue'/path.name)
            successor=dict(old,id=name+'-id-v3',argv=[PYTHON,'-m',MODULE+'.hierarchy_score_ids_v3','score',kind,*args[1:]],
                           registration=bind(REG),experiment_id='UC-B2-H1-score-ID-execution-v3',
                           source_bindings=[bind(p) for p in sources])
            enqueue(successor,deps)
    print(json.dumps(dict(registration=str(REG),successor_scores=len(candidates)),indent=2))


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    for b in r['parents']:checked(b)
    checked(r['qualification']);return r


def prepare(ds):
    registry();folder=evaluation.atlas.directory(ds)
    p=read(folder/'projection.json');a=np.load(checked(p['arrays']))
    old_folder=folder/'truth-fixed65536-at-262144';base=read(old_folder/'truth.json')
    original=read(folder/'truth-clean-65536/truth.json')
    qi=np.asarray(a['query_ids'],np.int64);ri=np.asarray(a['reference_ids'],np.int64)
    assert original['query_ids_sha256']==truth.array_sha256(qi)
    assert original['reference_ids_set_sha256']==truth.array_sha256(np.sort(ri[:65536]))
    assert base['source_truth_manifest']==bind(folder/'truth-clean-65536/truth.json')
    for filename,digest in original['files_sha256'].items():
        assert sha(old_folder/filename)==digest==base['files_sha256'][filename]
    new_folder=folder/'truth-fixed65536-at-262144-id-v3';new_folder.mkdir(exist_ok=True)
    for filename,digest in base['files_sha256'].items():
        target=new_folder/filename
        if not target.exists():os.link(old_folder/filename,target)
        assert sha(target)==digest
    corrected=dict(base,reference_ids_sha256=truth.array_sha256(ri),
                   reference_ids_set_sha256=truth.array_sha256(np.sort(ri)),
                   execution_registration=bind(REG),original_metadata=bind(old_folder/'truth.json'),
                   stable_id_hash_arithmetic='Canonical int64, identical numeric IDs; target arrays unchanged.')
    immutable(new_folder/'truth.json',corrected)
    check=observed_training.load_truth(new_folder);metrics._validate_truth(check,qi,ri)
    immutable(folder/'fixed-source-truth-id-v3.json',dict(status='complete',registration=bind(REG),
        original=bind(old_folder/'truth.json'),corrected=bind(new_folder/'truth.json'),
        original_source=bind(folder/'truth-clean-65536/truth.json'),all_target_array_hashes_unchanged=True,
        source_reference_rows=65536,candidate_reference_rows=262144,completed_utc=now()))


def score(kind,ds,population,model):
    registry();folder=evaluation.atlas.directory(ds)
    assert kind in ['fixed','fitted']
    target=fixed if kind=='fixed' else evaluation
    if kind=='fitted':
        assert population=='fitted'
        pre=read(folder/'prepare.json');router=np.load(checked(pre['router']))
        ri=np.asarray(router['training_ids'],np.int64)
        tr=observed_training.load_truth(folder/'truth-fitted')
        assert tr['query_ids_sha256']==truth.array_sha256(ri[:512])
        assert tr['reference_ids_set_sha256']==truth.array_sha256(np.sort(ri))
    else:
        assert population=='262144'
        record=read(folder/'fixed-source-truth-id-v3.json')
        corrected=checked(record['corrected'])
    old_subtruth=target.subtruth;old_loader=observed_training.load_truth;old_write=target.immutable
    def loader(path):
        if kind=='fixed' and Path(path)==folder/'truth-fixed65536-at-262144':
            return old_loader(corrected.parent)
        return old_loader(path)
    def attributed(path,value):
        value=dict(value,execution_registration=bind(REG))
        if kind=='fixed' and 'truth_manifest' in value:
            value['truth_manifest']=bind(corrected)
        old_write(path,value)
    target.subtruth=canonical_subtruth
    observed_training.load_truth=loader
    target.immutable=attributed
    try:target.score(ds,population,model)
    finally:
        target.subtruth=old_subtruth;observed_training.load_truth=old_loader;target.immutable=old_write


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
