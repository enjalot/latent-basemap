"""Unexecuted bounded metadata suite for the Bv2 dispatcher migration.

No numerical qualification. Actual process/lease/service paths are prohibited
by each isolated fixture; all mutable records live in registered temporary space.
"""
from pathlib import Path
import sys
import unittest

from . import common,durable_common
from . import test_architecture_metadata_v2 as metadata
from . import test_architecture_transition_v2 as transition
from . import test_architecture_dispatch_v1 as dispatcher


SOURCE_BINDINGS=[]
for binding in [*metadata.SOURCE_BINDINGS,*dispatcher.SOURCE_BINDINGS,
                *[common.bind(m.__file__) for m in (metadata,transition,dispatcher)]]:
    if binding not in SOURCE_BINDINGS:SOURCE_BINDINGS.append(binding)


def main(destination):
    if sys.flags.optimize:raise RuntimeError('Nonoptimized metadata fixture Python required')
    forbidden={'torch','numpy','scipy','sklearn','numba'}
    if any(name.split('.')[0] in forbidden for name in sys.modules):raise RuntimeError('Numerical import before metadata fixtures')
    assert sys.dont_write_bytecode
    assert Path(destination).is_absolute() and Path(destination).is_relative_to(common.ROOT/'reports')
    suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(metadata.MetadataFixture),
        unittest.TestSuite(transition.TransitionFixture(name) for name in sorted(transition.TransitionFixture.__dict__) if name.startswith('test_')),
        *[unittest.defaultTestLoader.loadTestsFromTestCase(cls) for cls in
          (dispatcher.DispatchFixtures,dispatcher.SettlementFixtures,dispatcher.BindingFixtures,dispatcher.LaunchFixtures)]])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if any(name.split('.')[0] in forbidden for name in sys.modules):raise RuntimeError('Numerical import during metadata fixtures')
    output=dict(status='passed' if result.wasSuccessful() else 'failed',tests_run=result.testsRun,
        failures=[dict(test=str(test),traceback=trace) for test,trace in result.failures+result.errors],
        source_bindings=SOURCE_BINDINGS+[common.bind(__file__)],completed_utc=common.now(),
        scope='Isolated stdlib metadata, scheduling and transition faults. No real enqueue, activation, lease, numerical arrays or native qualification.')
    durable_common.immutable(destination,output)
    return 0 if result.wasSuccessful() else 1


if __name__=='__main__':raise SystemExit(main(sys.argv[1]))
