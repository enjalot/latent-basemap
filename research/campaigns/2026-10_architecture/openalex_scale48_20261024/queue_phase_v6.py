"""Version5 resource scheduling with corrected canonical phase-spec bindings."""
from .common import *
from . import queue_phase_v5 as queue
from .phase_spec_bindings_v2 import transitions, policy


def run():
    proof = read(ROOT/'reports/phase-spec-binding-qualification-v2.json')
    assert proof['status'] == 'passed'
    assert proof['source'] == bind(Path(__file__).with_name('phase_spec_bindings_v2.py'))
    for p in proof['policies'].values():
        assert bind(p['path']) == p
    # Same controller loop and numerical scheduler; one combined phase call.
    queue.neural_transitions = transitions
    queue.umap_transition = lambda running: None
    queue.UMAP_POLICY = policy('umap')
    queue.run()


if __name__ == '__main__':
    run()
