"""Re-run the complete R58 audit around three exact statement substitutions."""
from .common import *
from . import fixed_map_reference_view_counting_v3 as fast
from . import qualify_fixed_map_reference_view as original_qualification
from . import fixed_map_reference_view_checks as checks
from .queue_phase_v11 import injected
from types import SimpleNamespace
import numpy as np


def run():
    original=fast.original;original.validate();assert fast.CHANGES==['unique_positions','lt','eq']
    rng=np.random.default_rng(580263)
    for length in [0,1,16,512]:
        for index in range(32):
            values=rng.integers(-64,65,length,dtype=np.int64)
            for v in [values,np.sort(values),np.arange(length,dtype=np.int64)]:assert fast.unique_position_count(v)==len(np.unique(v))
    fixture_bind=lambda p:dict(path=str(p),sha256='qualification-fixture') if Path(p)==fast.QUAL else bind(p)
    score=injected(fast.score_function,bind=fixture_bind)()
    assert score.__code__ is original.score.__code__
    proxy=SimpleNamespace(**original.__dict__)
    proxy.QUAL=fast.QUAL;proxy.core=fast.CORE;proxy.score=score;proxy.worker_init=fast.worker_init;proxy.score_rows=fast.score_rows
    def publish(path,value):
        if Path(path)==fast.QUAL:
            value=dict(value,adapter=bind(fast.__file__),original_producer=bind(original.__file__),original_core=bind(original.core.__file__),
                original_rank_core=bind(original.core.old.__file__),original_qualification=bind(original.QUAL),
                original_qualifier=bind(original_qualification.__file__),original_checks=bind(checks.__file__),
                counting_statement_changes=fast.CHANGES,all_other_rank_statements_unchanged=True,independent_uniqueness_predicate_checks=384,
                bound_sources=[*value['bound_sources'],bind(fast.__file__)])
        immutable(path,value)
    f=injected(original_qualification.run,e=proxy,core=fast.CORE,core_checks=injected(checks.run,core=fast.CORE),immutable=publish,__file__=__file__)
    assert f.__code__ is original_qualification.run.__code__;f();fast.validate()
    print('R58 exact counting adapter fully qualified without changing original sources.',flush=True)


if __name__=='__main__':run()
