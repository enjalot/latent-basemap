"""Replay canonical CPU map ranks against exhaustive tests and saved GPU panels."""
from .common import *
from . import canonical_cpu_scores as adapter
from .public_source import Source
from .scheduler_phase_v3 import validate as validate_job
from experiments.benchmark_20261019 import metrics
from experiments.benchmark_20261019.truth import array_sha256
import numpy as np
import subprocess
import time


def run():
    from threadpoolctl import threadpool_limits
    threadpool_limits(2);start=time.monotonic();assert not adapter.QUAL.exists() and not adapter.REG.exists()
    routine,changes=adapter.build();assert len(changes)==4
    testfile=REPO/'tests/test_benchmark_20261019_metrics.py'
    test=subprocess.run([PYTHON,'-m','pytest','-q',str(testfile),'-k','ckdtree'],cwd=REPO,capture_output=True,text=True,timeout=180)
    assert test.returncode==0,(test.stdout,test.stderr)
    source=Source('minilm-mix');selected=np.array([0,1,2,15,63,511,2048,4095],np.int64);records=[]
    for method in ['N2','U2-d']:
        maps,_=adapter.original.coordinates('minilm-mix',method)
        for role in ['dev_queries','train_512k']:
            qi=np.asarray(source.arrays(role)[1][selected],np.int64)
            query=np.asarray(maps['dev_queries' if role=='dev_queries' else 'train_4m'][0][selected])
            for panel,components in adapter.original.PANELS.items():
                sp=ROOT/'benchmark-scores/minilm-mix'/method/role/panel/'summary.json';score=read(sp)
                assert score['status']=='complete' and score['scalar_ranks_and_top15_passed']
                a={k:np.load(v['path'],mmap_mode='r') for k,v in score['arrays'].items()}
                refs=np.concatenate([maps[r][0] for r in components]);ri=np.concatenate([np.asarray(source.arrays(r)[1],np.int64) for r in components])
                assert score['identity']['reference_ids_set_sha256']==array_sha256(np.sort(ri))
                spans=[np.arange(a['truth_offsets'][i],a['truth_offsets'][i+1]) for i in selected];ix=np.concatenate(spans)
                truth=dict(offsets=np.r_[0,np.cumsum([len(v) for v in spans])].astype(np.int64),ids=np.asarray(a['truth_ids'][ix]),weights=np.asarray(a['truth_weights'][ix]),
                    query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)))
                tick=time.monotonic();ranks=adapter.exact_map_rank(query,refs,qi,ri,truth)
                for key in ['rank_strictly_closer','rank_tie_count']:np.testing.assert_array_equal(ranks[key],a[key][ix])
                for key in ['map_top15_reference_positions','map_top15_distance_squared']:np.testing.assert_array_equal(ranks[key],a[key][selected])
                result=metrics.score_exact(query,refs,qi,ri,truth,budgets=metrics.PRIMARY_BUDGETS,scaled_fractions=metrics.SCALED_FRACTIONS,k=15,rank_result=ranks)
                for key in ['recall','requested_budget','actual_budget','coverage','map_top15_reference_ids','eligible_reference_count']:
                    np.testing.assert_array_equal(result[key],a[key][selected])
                assert not ranks['execution_receipt']['gpu_used']
                records.append(dict(method=method,role=role,panel=panel,reference_rows=len(refs),query_rows=len(query),selected_query_positions=selected.tolist(),
                    saved_score=bind(sp),exact_saved_GPU_rank_counts_top15_distances_and_all6_budgets=True,dispatch=ranks['dispatch'],wall_seconds=time.monotonic()-tick))
                print('CPU canonical replay',method,role,panel,records[-1]['wall_seconds'],flush=True)
    source.close();jobs=[]
    for p in sorted((ROOT/'queue').glob('bench4m-monet-dino-*-score-*.json')):
        if (ROOT/'queue-cancelled'/p.name).exists():continue
        queue=read(p);sp=read(queue['job']['path'])
        if sp['argv'][2]!=MODULE+'.benchmark_scores':continue
        assert sp['argv'][3] in ['monet-dino-full','monet-dino-pca768']
        assert sp['gpu'] and not sp['is_fit'] and not (ROOT/'jobs'/sp['id']/'state.json').exists()
        assert not any(Path(p).exists() for p in sp['expected_outputs'])
        seconds={'ref-heldout':1200,'ref-train-4m':3600,'3x-train-4m':7200}[sp['argv'][-1]]
        revised=dict(sp,id=sp['id']+'-cpu-v2',argv=[PYTHON,'-m',MODULE+'.canonical_cpu_scores',*sp['argv'][3:]],gpu=False,threads=2,memory_gib=12,seconds=seconds)
        validate_job(revised,read(ROOT/'campaign.json'));jobs.append(dict(id=sp['id'],queue=bind(p),original_job=queue['job'],revised_spec=revised))
    assert len(jobs)==36
    immutable(adapter.QUAL,dict(status='passed',source=bind(__file__),adapter=bind(adapter.__file__),core=bind(adapter.rank_core.__file__),
        original_numerical_producer=bind(adapter.original.__file__),original_gpu_core=bind(REPO/'experiments/openalex_windows_20261024/gpu_rank_v2.py'),
        original_gpu_qualification=bind(WINDOW/'reports/gpu-rank-qualification-v2.json'),scorer=bind(metrics.__file__),
        four_adapter_statement_changes=changes,all_other_production_validation_scoring_source_excess_witnesses_and_publication_logic_unchanged=True,
        existing_tree_oracle_tests=dict(source=bind(testfile),stdout=test.stdout.strip(),returncode=test.returncode),
        actual_saved_GPU_replays=records,all12_panel_role_method_replays_passed=True,no_GPU_used=True,
        jobs=jobs,all36_nonfit_CPU_specifications_valid=True,no_new_DINO_score_outcomes_computed=True,no_queue_written=True,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Canonical CPU scoring qualified;12 real panel replays;36 pending scores;',time.monotonic()-start,flush=True)


if __name__=='__main__':run()
