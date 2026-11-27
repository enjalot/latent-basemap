"""Read existing local update scores with verified public heldout family groups."""
from .common import *
from .tile_update_fit import episode
from .tile_update_score import ARMS
from .heldout_identity_components import OUT
from experiments.benchmark_20261019.review_development_reports import bootstrap
import numpy as np


def run():
    groups_receipt=read(OUT)
    assert groups_receipt['status']=='complete' and groups_receipt['dev_all4096_components_replayed_bitwise']
    assert groups_receipt['registered_owner_count_replayed'] and groups_receipt['global_closure_used']
    b=groups_receipt['groups'];assert bind(b['path'])==b;groups=np.load(b['path'],mmap_mode='r')
    records=[]
    for b in read(ROOT/'data/tile-updates/complete.json')['episodes']:
        p,r,a=episode(b['path'],{'query_rows'})
        basepath=ROOT/'tile-updates/frozen_insert'/f'cell{r["cell"]:04d}'/'scores/summary.json';baseline=read(basepath)
        ba=baseline['scores']['queries']['arrays']['recall'];assert bind(ba['path'])==ba
        control=np.load(ba['path']);g=groups[a['query_rows']];families=len(np.unique(g))
        for arm in ARMS:
            sp=ROOT/'tile-updates'/arm/f'cell{r["cell"]:04d}'/'scores/summary.json';s=read(sp);fit=read(s['fit']['path'])
            assert s['status']==fit['status']=='complete' and s['episode']==bind(p)
            sb=s['scores']['queries']['arrays']['recall'];assert bind(sb['path'])==sb
            values=np.load(sb['path']);np.testing.assert_allclose(values.mean(axis=0),s['scores']['queries']['means'],rtol=0,atol=1e-14)
            delta=values-control;assert delta.shape==(128,6)
            records.append(dict(cell=r['cell'],arm=arm,old_count=r['old_count'],incoming_count=r['incoming_count'],query_count=128,
                query_families=families,family_count_at_least30=families>=30,
                queries=s['scores']['queries']['means'],query_delta_from_frozen_insertion=delta.mean(axis=0).tolist(),
                query_paired_family_ci95=[bootstrap(delta[:,j],g).tolist() for j in range(6)],
                fitted_old=s['scores']['references']['old_means'],fitted_incoming=s['scores']['references']['incoming_means'],
                fitted_population_weighted=s['scores']['references']['population_weighted_means'],
                local_radius_spearman_sample=s['local_radius_spearman_sample'],
                patch_point_bytes=fit['patch_point_bytes'],whole_tile_point_bytes=fit['whole_tile_point_bytes'],
                changed_old_fraction=fit['old_coordinate_changes_fraction'],old_movement=fit['old_movement_over_previous_map15_radius_quantiles'],
                timing=fit['timing'],hardware='GPU' if arm=='restricted512' else 'CPU',score=bind(sp),fit=s['fit']))
    timing=ROOT/'reports/tile-update-single-batch-timing-v1.json';assert read(timing)['status']=='complete'
    write(ROOT/'reports/round05-tile-update-readout-v2.json',dict(status='complete',records=records,batch_timing=bind(timing),
        registration=bind(ROOT/'registrations/round05-tile-updates-v1.json'),family_groups=bind(OUT),
        previous_failed_readout=bind(ROOT/'jobs/r05-tile-update-readout/receipt.json'),
        correction='Original summary assumed a nonexistent ref_heldout family file. Reconstruct global identity closure from bound metadata,verify all4096existing devgroups andthe999989registered heldoutcomponent count,then index the128local queryrows. No fit,insertion,truth,score orquery selection changes.',
        limits='Six purposively selected owners,not a representative global-map sample. Local source-neighbor universe andlocalFFR denominator. Fitted recall andindependent-query recall are separate;pointwise family intervals are not selection-adjusted. CPU/GPU latency labels remain separate.',
        source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':run()
