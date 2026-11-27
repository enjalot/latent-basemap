"""Fixed-panel exact scoring and paired contrasts for the update factorial."""
from .common import *
from .jobs import enqueue,spec
import numpy as np
import sys
import time

REG=ROOT/'registrations/support-update-factorial-v1.json'
SCORE_REG=ROOT/'registrations/support-update-scoring-v1.json'


def name(cell): return f"n{cell['support']//1000000}m-u{cell['updates']}"


def register():
    from experiments.openalex_scale48_20261024 import canonical_cpu_scores_v2, recall_budget_core
    qualification=PRIOR/'reports/canonical-cpu-scores-qualification-v2.json'
    canonical_cpu_scores_v2.validate()
    control=PRIOR/'benchmark-scores/openalex-denseon/N2/dev_queries/ref-heldout/summary.json'
    cells=read(REG)['cells']
    outputs=[]
    for cell in cells:
        outputs.append(dict(cell=name(cell),path=str(ROOT/'scores/dose'/name(cell)/'summary.json')))
    immutable(SCORE_REG,dict(status='registered',factorial=bind(REG),source=bind(__file__),
        rank_qualification=bind(qualification),rank_adapter=bind(canonical_cpu_scores_v2.__file__),
        inverse_core=bind(recall_budget_core.__file__),canonical4m_control=bind(control),
        truth=read(control)['identity']['truth'],outputs=outputs,
        scope='Same fixed4096 development queries and1M heldout references in every cell; unchanged canonical tie-aware metric arithmetic. Full-reference scalar witnesses and4M canonical replay qualify the new orchestration.',
        inference='Ten thousand paired query-bootstrap draws;95% and99% intervals for five primaryB15 contrasts; single training seed, no adaptive fresh-data access.'))
    for cell in cells:
        fp=cell['fit_receipt']['path'] if cell['reuse'] else cell['fit_receipt_path']
        dependencies=[{**bind(SCORE_REG),'status':'registered'},dict(path=fp,status='complete')]
        enqueue(spec('dose-score-'+name(cell),MODULE+'.dose_score',['run',name(cell)],
            threads=2,memory=8,seconds=900,disk=.1,outputs=[ROOT/'scores/dose'/name(cell)/'summary.json']),dependencies=dependencies)
    enqueue(spec('dose-factorial-report-v1',MODULE+'.dose_score',['report'],threads=1,memory=2,
        seconds=300,disk=.01,outputs=[ROOT/'reports/support-update-factorial-v1.json']),
        dependencies=[dict(path=v['path'],status='complete') for v in outputs])


def run(key):
    from experiments.openalex_scale48_20261024 import canonical_cpu_scores_v2 as ranker, recall_budget_core
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.benchmark_20261019 import metrics
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.benchmark_20261019.truth import array_sha256
    start=time.monotonic();reg=read(SCORE_REG)
    assert reg['source']==bind(__file__);checked(reg['factorial']);checked(reg['truth'])
    ranker.validate();cell=next(v for v in read(REG)['cells'] if name(v)==key)
    fp=Path(cell['fit_receipt']['path'] if cell['reuse'] else cell['fit_receipt_path'])
    fit=read(fp);assert fit['status']=='complete' and fit['realized_positive_lr_updates']==cell['updates']
    assert fit['binding']['train_rows']==cell['support'] and fit['saved_model_reload_validation']['passed']
    values=fit['inference_roles'];source=Source('openalex-denseon')
    def maps(role):
        b=values[role]['coordinates'];assert sha(b['path'])==b['sha256']
        assert sha(values[role]['ids_path'])==values[role]['ids_sha256']
        return np.load(b['path'],mmap_mode='r')
    q=maps('dev_queries');refs=maps('ref_heldout')
    qi=np.asarray(source.arrays('dev_queries')[1],np.int64);ri=np.asarray(source.arrays('ref_heldout')[1],np.int64)
    np.testing.assert_array_equal(qi,np.load(values['dev_queries']['ids_path']))
    np.testing.assert_array_equal(ri,np.load(values['ref_heldout']['ids_path']))
    assert q.shape==(4096,2) and refs.shape==(1000000,2)
    metadata,arrays=_load_truth_panel(Path(reg['truth']['path']).parent)
    truth={**metadata,**arrays};metrics._validate_truth(truth,qi,ri,15)
    ranks=ranker.exact_map_rank(q,refs,qi,ri,truth,k=15)
    identity=dict(dataset='openalex-denseon',method=key,training_rows=cell['support'],successful_updates=cell['updates'],
        dimension=2,query_role='dev_queries',reference_panel='ref-heldout',reference_component_roles=['ref_heldout'],
        query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)),fit=bind(fp),truth=reg['truth'])
    result=metrics.score_exact(q,refs,qi,ri,truth,budgets=metrics.PRIMARY_BUDGETS,
        scaled_fractions=metrics.SCALED_FRACTIONS,k=15,rank_result=ranks,comparison_identity=identity)
    witnesses=np.linspace(0,4095,6,dtype=int);order=np.argsort(ri,kind='stable')
    for row in witnesses:
        d=np.zeros(len(refs),np.float64)
        for axis in range(2):
            dx=np.asarray(refs[:,axis],np.float64)-np.float64(q[row,axis]);d+=dx*dx
        d[ri==qi[row]]=np.inf
        a,b=truth['offsets'][row:row+2];positions=order[np.searchsorted(ri[order],truth['ids'][a:b])]
        for j,position in enumerate(positions):
            assert np.count_nonzero(d<d[position])==result['rank_strictly_closer'][a+j]
            assert np.count_nonzero(d==d[position])==result['rank_tie_count'][a+j]
        cutoff=np.partition(d,14)[14];eligible=np.flatnonzero(d<=cutoff)
        top=eligible[np.lexsort((ri[eligible],d[eligible]))][:15]
        np.testing.assert_array_equal(ri[top],result['map_top15_reference_ids'][row])
    excess,excess_receipt=metrics._top15_source_excess(source.store,source.arrays('ref_heldout')[0],
        source.vectors('dev_queries',np.arange(4096)),result,arrays['cutoff'],metadata['metric'])
    result['top15_source_distance_excess']=excess;source.close()
    inverse=recall_budget_core.inverse(result)
    replay=[]
    if cell['support']==4000000 and cell['updates']==650874:
        original=read(checked(reg['canonical4m_control']))
        for field in ['recall','rank_strictly_closer','rank_tie_count','map_top15_reference_ids','actual_budget']:
            np.testing.assert_array_equal(result[field],np.load(original['arrays'][field]['path']));replay.append(field)
    out=ROOT/'scores/dose'/key;out.mkdir(parents=True,exist_ok=False);saved={}
    for field,value in result.items():
        if isinstance(value,np.ndarray):
            path=out/(field+'.npy');np.save(path,value);saved[field]=bind(path)
    inverse_saved={}
    for field,value in inverse.items():
        if isinstance(value,np.ndarray):
            path=out/('inverse-'+field+'.npy');np.save(path,value);inverse_saved[field]=bind(path)
    immutable(out/'summary.json',dict(status='complete',identity=identity,registration=bind(SCORE_REG),arrays=saved,
        global_recall=result['recall'].mean(0).tolist(),score=metrics._summary(result),
        inverse_arrays=inverse_saved,inverse_summary=recall_budget_core.describe(inverse),
        source_distance_excess=metrics._distance_excess_summary(excess),source_read_receipt=excess_receipt,
        full_reference_scalar_witnesses=witnesses.tolist(),canonical4m_replayed_arrays=replay,
        rank_execution=ranks['execution_receipt'],elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print(key,result['recall'].mean(0).tolist(),flush=True)


def report():
    reg=read(SCORE_REG);cells=read(REG)['cells'];values={};records=[]
    for cell in cells:
        p=ROOT/'scores/dose'/name(cell)/'summary.json';d=read(p);assert d['status']=='complete'
        values[(cell['support'],cell['updates'])]=np.load(checked(d['arrays']['recall']))
        records.append(dict(cell=cell,score=bind(p),recall=d['global_recall'],inverse=d['inverse_summary']))
    a=values[(2000000,323102)];b=values[(2000000,650874)];c=values[(4000000,323102)];d=values[(4000000,650874)]
    deltas={'data_at_low_updates':c-a,'data_at_high_updates':d-b,
            'updates_at_2m':b-a,'updates_at_4m':d-c,'interaction':(d-c)-(b-a)}
    rng=np.random.default_rng(20261026);draws={k:[] for k in deltas}
    for _ in range(100):
        sample=rng.integers(4096,size=(100,4096))
        for key,value in deltas.items():draws[key].extend(value[sample].mean(1))
    contrasts={k:dict(mean=v.mean(0).tolist(),ci95=np.quantile(draws[k],[.025,.975],axis=0).tolist(),
        ci99=np.quantile(draws[k],[.005,.995],axis=0).tolist()) for k,v in deltas.items()}
    immutable(ROOT/'reports/support-update-factorial-v1.json',dict(status='complete',registration=bind(REG),
        scoring_registration=bind(SCORE_REG),cells=records,contrasts=contrasts,
        original_diagonal_gain=(d-a).mean(0).tolist(),
        interval_scope='Paired development queries, fixed supports and seed. FiveB15 primary contrasts use99% pointwise intervals for a Bonferroni95% family; secondary-budget intervals are descriptive.',
        limitations=read(REG)['remaining_confounds'],completed_utc=now()))
    print(json.dumps({k:v['mean'][0] for k,v in contrasts.items()}))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
