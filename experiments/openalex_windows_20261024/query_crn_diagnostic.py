"""Measure the effect of changing the random stream without reopening truth."""
from .common import *
import numpy as np


def run():
    reg = read(ROOT/'registrations/round52-v1.json')
    name = reg['teacher']
    old = 'queryfermi3_source01_t01_r1_u64_padded'
    new = 'queryfermi3_source01_anchorcrn_t01_r1_u64'
    records = []
    for role, n in [('dev_queries', 4096), ('ref_heldout', 1000000)]:
        paths = [ROOT/'placements'/name/m/f'{role}.00000000-{n}.json' for m in (old, new)]
        receipts = list(map(read, paths))
        for receipt in receipts:
            assert receipt['status'] == 'complete'
            assert bind(receipt['coordinates']['path']) == receipt['coordinates']
        a, b = [np.load(v['coordinates']['path'], mmap_mode='r') for v in receipts]
        displacement = np.linalg.norm(b-a, axis=1)
        records.append(dict(role=role, rows=n, receipts=list(map(bind, paths)),
            bitwise_equal_rows=int(np.all(a == b, axis=1).sum()),
            changed_rows=int(np.any(a != b, axis=1).sum()),
            displacement_quantiles=np.quantile(displacement, [0, .5, .9, .99, 1]).tolist(),
            max_component_difference=float(np.max(abs(b-a)))))
    write(ROOT/'reports/round52-crn-coordinate-diagnostic-v1.json', dict(status='complete',
        records=records, evaluation_truth_opened=False, source=bind(Path(__file__)), completed_utc=now()))
    print(records, flush=True)


if __name__ == '__main__':
    run()
