"""Same public200epoch/nsr60 local fits in all1283D windows; eight exact reuses."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import time
from openalex_full3d_common import *
import openalex_4m_window_pilot as pilot

OUT = FITS
pilot.OUT = OUT
pilot.GRAPHS = GRAPHS


def one(w):
    graph = GRAPHS/f'3d-w{w:03d}'
    while not (graph/'complete.json').exists():
        check()
        if (GRAPHS/'terminal.json').exists(): assert read(GRAPHS/'terminal.json')['status'] == 'complete'
        time.sleep(5)
    assert read(graph/'complete.json')['graph_gate_passed']
    return pilot.one((3, w))


def run():
    queued = time.monotonic(); wait(H/'monet-scale-fits1m-v1', success=False)
    begin(OUT, 'fits')
    for name, digest in read(pilot.VENDOR/'manifest.json').items(): checked(pilot.VENDOR/name, digest)
    # Wait for graph controller admission, before spending the12CPU fit reservation.
    while not all((GRAPHS/f'3d-w{w:03d}/complete.json').exists() for w in PILOT_WINDOWS):
        check()
        if (GRAPHS/'terminal.json').exists(): assert read(GRAPHS/'terminal.json')['status'] == 'complete'
        time.sleep(5)
    start = time.monotonic(); records = {}
    for w in PILOT_WINDOWS:
        key = f'3d-w{w:03d}'; rec = reuse(H/'openalex-4m-window-pilot-v1'/key, OUT/key)
        assert (rec['dimension'], rec['window'], rec['epochs'], rec['negative_sample_rate']) == (3, w, 200, 60)
        checked(GRAPHS/key/'complete.json', rec['graph_receipt_sha256']); records[w] = rec
    with ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, w) for w in range(128) if w not in PILOT_WINDOWS]
        for future in as_completed(futures):
            rec = future.result(); records[rec['window']] = rec
            write(OUT/'progress.json', {'status': 'fitting_full3D_original_recipe', 'utc': now(), 'completed_windows': len(records), 'total_windows': 128,
                                      'active_seconds': time.monotonic()-start})
    wait(GRAPHS); assert read(GRAPHS/'summary.json')['all_graphs_qualified']
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-queued,
          'active_seconds': time.monotonic()-start, 'regions': [records[w] for w in range(128)],
          'new_fits': 120, 'pilot_fits_reused': 8, 'graph_summary_sha256': sha(GRAPHS/'summary.json'),
          'protocol_sha256': PROTOCOL_SHA, 'global_support_assembly_required': False,
          'candidate_query_quality_computed': False, 'new_confirmation_used': False, 'final_test_queries_used': False})


if __name__ == '__main__': run()
