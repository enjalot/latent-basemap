"""Source-distance quality of actual retrieved map neighbors, separate from identity recall."""
from .common import *
from .public_source import Source
from experiments.benchmark_20261019.metrics import _top15_source_excess,_distance_excess_summary
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
import numpy as np
import sys


def run(summary_path,output):
    p=Path(summary_path);s=read(p);assert s['status']=='complete'
    fit=read(s['identity']['fit']['path']);source=Source(s['identity']['dataset'])
    b=s['arrays']['map_top15_reference_positions'];assert bind(b['path'])==b
    positions=np.load(b['path']);n=s['reference_count']
    refs=source.arrays(fit['reference_role'])[0][:n];q=source.vectors('dev_queries')
    tp=Path(s['identity']['truth']['path']);assert bind(tp)==s['identity']['truth']
    truth,a=_load_truth_panel(tp.parent)
    excess,receipt=_top15_source_excess(source.store,refs,q,dict(map_top15_reference_positions=positions),a['cutoff'],truth['metric'])
    assert np.isfinite(excess).all() and (excess>=0).all()
    source.close();out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    np.save(out.with_suffix('.npy'),excess)
    write(out,dict(status='complete',score=bind(p),source_excess=bind(out.with_suffix('.npy')),
        summary=_distance_excess_summary(excess),read_receipt=receipt,
        definition='max(source cosine distance of each returned map neighbor minus source15 cutoff,0); lower is better. FP32 component cosine convention matches benchmark source truth.',
        source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':run(*sys.argv[1:])
