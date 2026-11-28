"""Qualify the existing outward-rounded box counter on native FP64 maps."""
from .common import *
from experiments.openalex_scale48_20261024 import cpu_box_rank_v2 as parent
from experiments.benchmark_20261019 import metrics
from experiments.benchmark_20261019.truth import array_sha256
import ast
import inspect
import numpy as np
import time

QUAL = ROOT/'reports/fp64-box-rank-qualification-v1.json'


def build():
    tree = ast.parse(inspect.getsource(parent.exact_map_rank_tree))
    original = ast.parse('qm.dtype!=np.float32 or rm.dtype!=np.float32',mode='eval').body
    replacement = ast.parse('qm.dtype not in (np.float32,np.float64) or rm.dtype not in (np.float32,np.float64)',mode='eval').body
    count = 0
    class Adapter(ast.NodeTransformer):
        def visit_If(self,node):
            nonlocal count
            if ast.dump(node.test) == ast.dump(original):
                node.test = replacement; count += 1
            return self.generic_visit(node)
    tree = Adapter().visit(tree); ast.fix_missing_locations(tree)
    assert count == 1
    env = dict(parent.__dict__)
    exec(compile(tree,__file__,'exec'),env)
    return env['exact_map_rank_tree']


def validate():
    q = read(QUAL)
    assert q['status']=='passed' and q['source']==bind(__file__)
    assert q['parent']==bind(parent.__file__) and q['metric']==bind(metrics.__file__)


def exact_map_rank(q,r,qi,ri,truth,*,k=15):
    validate(); start=time.monotonic();cpu=time.process_time()
    value=build()(q,r,qi,ri,truth,k=k)
    value['execution_receipt']=dict(gpu_used=False,qualification=bind(QUAL),core=bind(parent.__file__),
        dtype_admission_adapter=bind(__file__),dispatch=value['dispatch'],
        distance_arithmetic=value['distance_arithmetic'],
        wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu)
    return value


def qualify():
    rng=np.random.default_rng(20261026);routine=build();cases=0;bounds=0;start=time.monotonic()
    for dimension in [2,3]:
        for scale in [1e-100,1e-10,1.,1e10,1e100]:
            for variant in ['normal','duplicates','nextafter','collapsed']:
                r=rng.uniform(-1,1,(513,dimension))*scale
                if variant=='duplicates':r[::3]=r[1]
                if variant=='nextafter':r[:]=np.nextafter(np.full_like(r,scale),np.zeros_like(r));r[::2]=scale
                if variant=='collapsed':r[:]=r[0]
                q=rng.uniform(-1,1,(12,dimension))*scale;q[:4]=r[:4]
                ri=rng.permutation(np.arange(len(r),dtype=np.int64)*3+100)
                qi=np.r_[ri[:4],np.arange(8,dtype=np.int64)+10000000]
                ids=[rng.choice(ri[ri!=qid],size=21,replace=False) for qid in qi]
                truth=dict(offsets=np.arange(13,dtype=np.int64)*21,ids=np.concatenate(ids),
                    weights=np.full(12*21,15/21,np.float64),query_ids_sha256=array_sha256(qi),
                    reference_ids_set_sha256=array_sha256(np.sort(ri)))
                value=routine(q,r,qi,ri,truth)
                expected=metrics.score_exact(q,r,qi,ri,truth,chunk_rows=37,scaled_fractions=metrics.SCALED_FRACTIONS)
                for key in ['rank_strictly_closer','rank_tie_count','map_top15_reference_positions','map_top15_distance_squared']:
                    np.testing.assert_array_equal(value[key],expected[key])
                actual=metrics.score_exact(q,r,qi,ri,truth,rank_result=value,scaled_fractions=metrics.SCALED_FRACTIONS)
                for key in ['recall','coverage','map_top15_reference_ids','requested_budget','actual_budget']:
                    np.testing.assert_array_equal(actual[key],expected[key])
                for query in q:
                    low,high=parent._distance_bounds(query,r.min(0),r.max(0));d=metrics._map_distance(query,r)
                    assert (low<=d).all() and (d<=high).all();bounds+=1
                cases+=1
    immutable(QUAL,dict(status='passed',source=bind(__file__),parent=bind(parent.__file__),metric=bind(metrics.__file__),
        numerical_function_change='Only dtype admission expanded from FP32 to FP32 or FP64. No casts, pruning arithmetic, ranking, ties, or top15 selection changed.',
        synthetic_exhaustive_cases=cases,interval_enclosure_checks=bounds,dimensions=[2,3],
        scales=[1e-100,1e-10,1.,1e10,1e100],variants=['normal','duplicates','nextafter','collapsed'],
        self_exclusion_fractional_truth_and_native_FP64_ulp_cases=True,
        real_map_requirement='Each production map requires six exhaustive scalar witnesses; composition additionally replays all4096 old GPU-scored control queries.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Native FP64 box rank qualified',cases,'cases',flush=True)


if __name__=='__main__':qualify()
