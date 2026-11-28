"""Test whether random_state is an effective treatment in the actual 4M map."""
from .common import *
from .jobs import enqueue, spec
import multiprocessing as mp
import numpy as np
import sys
import time

REG = ROOT / 'registrations' / 'actual4m-seed-effect-audit-v1.json'
RESULT = ROOT / 'reports' / 'actual4m-seed-effect-audit-v1.json'


def register():
    from experiments.openalex_scale48_20261024 import reference_core
    regpath = PRIOR / 'data/support-reference-transfer/support4m-reference4m-direct512/cold-registration.json'
    reg = read(regpath)
    partition = read(checked(reg['partition']))
    graph = read(checked(reg['graph']))
    selected = [0, len(graph['files']) // 2]
    value = dict(status='registered', original_registration=bind(regpath),
        partition=reg['partition'], graph=reg['graph'], core=bind(reference_core.__file__),
        initial=partition['initial'], references=4000000,
        files=[dict(index=i, graph=graph['files'][i]) for i in selected],
        seed_increments=[0, 1, 2],
        hypothesis='Explicit source initialization and deterministic Barnes-Hut gradients may make random_state ineffective.',
        rule='Use graph file positions 0 and midpoint without looking at numerical outcomes; compare baseline seed42+file index against +1/+2.',
        decision='If all outputs are bitwise equal, do not treat seed-only full-map repeats as independent robustness evidence. Register an initialization or upstream-teacher perturbation instead.',
        source=bind(__file__))
    immutable(REG, value)
    enqueue(spec('actual4m-seed-effect-audit-v1', MODULE + '.seed_audit', ['run'],
        threads=2, memory=8, seconds=1800, disk=.1, fit=True,
        outputs=[RESULT], python=TSNE_PYTHON), dependencies=[{**bind(REG), 'status':'registered'}])


def task(item):
    from experiments.openalex_scale48_20261024.reference_core import filter_references, cold_layout
    from threadpoolctl import threadpool_limits
    reg, selected, increment = item
    with threadpool_limits(1):
        start = time.monotonic()
        with np.load(checked(selected['graph'])) as g:
            rows, neighbors = filter_references(g['rows'], g['indices'], reg['references'])
        world = np.asarray(np.load(reg['initial']['path'], mmap_mode='r')[rows], np.float64)
        result = cold_layout(world, neighbors, 42 + selected['index'] + increment)
        path = ROOT / 'data' / 'seed-audit' / f"leafindex{selected['index']}-increment{increment}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, result)
        return dict(file_index=selected['index'], increment=increment, coordinates=bind(path),
                    rows=len(rows), seconds=time.monotonic()-start)


def run():
    reg = read(REG)
    for key in ('core','initial','partition','graph','original_registration'):
        checked(reg[key])
    assert reg['source'] == bind(__file__)
    tasks = [(reg, selected, increment) for selected in reg['files'] for increment in reg['seed_increments']]
    with mp.get_context('spawn').Pool(2) as pool:
        outputs = list(pool.imap_unordered(task, tasks))
    comparisons = []
    for selected in reg['files']:
        values = sorted([v for v in outputs if v['file_index'] == selected['index']], key=lambda v:v['increment'])
        base = np.load(values[0]['coordinates']['path'])
        for value in values[1:]:
            current = np.load(value['coordinates']['path'])
            comparisons.append(dict(file_index=selected['index'], increment=value['increment'],
                bitwise_equal=bool(np.array_equal(base,current)),
                maximum_absolute_difference=float(np.max(np.abs(base-current)))))
    unchanged = all(v['bitwise_equal'] for v in comparisons)
    immutable(RESULT, dict(status='complete', registration=bind(REG), outputs=outputs,
        comparisons=comparisons, seeds_change_output=not unchanged,
        scope='Two deterministic preselected leaves of the actual4M-support,4M-reference,direct512,cold1000 map; not a full-map variability estimate.',
        next_step='Register initial-condition sensitivity; seed-only reruns carry no variability evidence in this audit.' if unchanged else 'Run full-map seed replications under a separate frozen contract.',
        completed_utc=now()))
    print(json.dumps({'status':'complete','seeds_change_output':not unchanged}))


if __name__ == '__main__':
    globals()[sys.argv[1]]()
