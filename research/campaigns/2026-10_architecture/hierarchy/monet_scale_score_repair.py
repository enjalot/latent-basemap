"""Reuse validated region outputs after fixing one aggregation dictionary key."""
import os
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked
import monet_scale_scores as scores

OUT = H/'monet-scale-scores200k-v2'
OLD = H/'monet-scale-scores200k-v1'
scores.OUT = OUT


def run():
    started = time.monotonic(); plan = read(H/'monet-scale-score200k-repair-intent-v1.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    values = {2: {}, 3: {}}; records = []
    for d in [2, 3]:
        for w in scores.WINDOWS:
            scores.check(); key = f'{d}d-w{w:02d}'; original = OLD/key; record = scores.bound_record(original)
            path = OUT/key; path.mkdir()
            for name, digest in record['files'].items(): os.link(original/name, path/name)
            values[d][w] = {}
            for panel in ['regional200k', 'global']:
                values[d][w][panel] = {}
                for case in scores.CASES:
                    array = np.load(path/f'{case}-{panel}-recall.f64.npy')
                    assert array.shape == (128 if panel == 'regional200k' else 16, 3)
                    np.testing.assert_allclose(array.mean(0), record['means'][panel][case], atol=1e-14, rtol=0)
                    values[d][w][panel][case] = array
            record.update(reused_region_receipt_sha256=sha(original/'complete.json'), no_region_recomputation=True)
            write(path/'complete.json', record); records.append(record)
    result = scores.analyze(values)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started, **result,
          'regions': records, 'confirmation_quality_opened': False, 'production_promotion': False,
          'global_truth_summary_sha256': sha(scores.GLOBAL/'summary.json'),
          'repair': 'Fixedmissingpanelkeyinregionalcontrastaggregation. All8regionsbyteidenticalhardlinked;unchanged48contrasts,exactbootstrap,thresholds,truth,queryroles.',
          'scope': 'Same1024olddevelopmentqueries;fixed200Kregionaltruthand128fixedglobalprobequeries. Original48Kframe/capforallsizes. Regionalcandidateviews,notfullglobalmapretrieval. Fourregionsperdimensionpilotonly.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
