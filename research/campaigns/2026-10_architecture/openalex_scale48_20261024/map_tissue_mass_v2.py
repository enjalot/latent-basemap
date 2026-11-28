"""Additive fog correction: clip in histogram-edge precision and conserve mass."""
from .common import *
from .map_tissue import available_levels
import numpy as np
import math
import time
import sys


def histogram2d(xy,extent,bins,chunk=2000000):
    x0,x1,y0,y1=extent;ex=np.linspace(x0,x1,bins+1);ey=np.linspace(y0,y1,bins+1)
    counts=np.zeros((bins,bins),np.int64)
    for a in range(0,len(xy),chunk):
        # Preserve the inherited input cast, then use FP64 for clipping so that
        # an edge cannot round outward and disappear from the histogram.
        points=np.asarray(xy[a:a+chunk],np.float32).astype(np.float64)
        x=np.clip(points[:,0],x0,x1);y=np.clip(points[:,1],y0,y1)
        h,_,_=np.histogram2d(x,y,bins=[ex,ey]);counts+=h.astype(np.int64)
    assert counts.sum()==len(xy)
    return counts


def revised(old,counts):
    result=dict(old);total=int(counts.sum());peak=int(counts.max());threshold=float(old['threshold'])
    raw=peak*threshold;cutoff=max(raw,1.);occupied=counts>0;low=occupied&(counts<cutoff)
    result.update(total_points_binned=total,peak_bin_count=peak,low_bin_cutoff=cutoff,low_bin_cutoff_raw=raw,
        absolute_floor_binding=bool(raw<1.),resolution_levels=int(math.floor(raw)),degenerate=bool(math.floor(raw)<1),
        occupied_bins=int(occupied.sum()),occupied_bin_fraction=float(occupied.mean()),
        low_density_bins=int(low.sum()),low_density_mass_fraction=float(counts[low].sum()/total),fog=float(counts[low].sum()/total),
        positive_integer_count_levels_below_strict_cutoff=available_levels(cutoff),
        threshold_cannot_label_any_occupied_bin=available_levels(cutoff)==0,
        legacy_degenerate_flag_preserved=bool(math.floor(raw)<1),
        histogram_sha256=hashlib.sha256(counts.tobytes()).hexdigest(),
        clipping_precision='FP64 after unchanged FP32 coordinate conversion;identical inherited extent andbin edges.')
    return result


def qualify():
    from experiments.metrics.collapse_fog import _binned_counts
    points=np.array([[-10.,0.],[10.,0.],[0.,-10.],[0.,10.],[0.,0.]],np.float32)
    extent=[-.1,.1,-.1,.1];legacy=_binned_counts(points,extent,8);actual=histogram2d(points,extent,8,chunk=2)
    expected=np.zeros((8,8),np.int64)
    for i,j in [(0,4),(7,4),(4,0),(4,7),(4,4)]:expected[i,j]+=1
    assert legacy.sum()==1;np.testing.assert_array_equal(actual,expected)
    rng=np.random.default_rng(85);x=rng.normal(size=(4097,2)).astype(np.float32)
    for extent in [[-.1,.1,-1.1,1.1],[-3.,3.,-2.,2.]]:
        h=histogram2d(x,extent,19,chunk=127)
        edges=[np.linspace(extent[0],extent[1],20),np.linspace(extent[2],extent[3],20)]
        ij=[]
        for axis in range(2):
            values=np.clip(x[:,axis].astype(np.float64),edges[axis][0],edges[axis][-1])
            ij.append(np.minimum(18,np.searchsorted(edges[axis],values,side='right')-1))
        dense=np.bincount(ij[0]*19+ij[1],minlength=19**2).reshape(19,19)
        np.testing.assert_array_equal(h,dense)
        np.testing.assert_array_equal(h,histogram2d(x[::-1],extent,19,chunk=233))
    write(ROOT/'reports/map-tissue-mass-qualification-v2.json',dict(status='passed',
        outward_fp32_edge_rounding_failure_reproduced=True,analytic_edge_clipping_oracle=True,
        independent_searchsorted_histogram_oracle=True,chunk_and_row_order_replay_bitwise=True,
        every_input_point_counted_once=True,core=bind(Path(__file__)),
        original_tissue_core=bind(Path(__file__).with_name('map_tissue.py')),
        legacy_histogram_core=bind(REPO/'experiments/metrics/collapse_fog.py'),completed_utc=now()))


def output(path):return ROOT/'reports/map-tissue-mass-v2'/Path(path).relative_to(ROOT/'reports/map-tissue')


def run(path):
    start=time.monotonic();p=Path(path);old=read(p);assert old['status']=='complete'
    qual=ROOT/'reports/map-tissue-mass-qualification-v2.json';q=read(qual)
    assert q['status']=='passed' and q['core']==bind(Path(__file__))
    assert q['original_tissue_core']==old['source']==bind(Path(__file__).with_name('map_tissue.py'))
    assert q['legacy_histogram_core']==bind(REPO/'experiments/metrics/collapse_fog.py')
    assert bind(old['coordinates']['path'])==old['coordinates']
    xy=np.load(old['coordinates']['path'],mmap_mode='r')[:old['reference_count']]
    assert xy.shape==(old['reference_count'],old['dimension'])
    grids=[];differences=[]
    for grid in old['fog']:
        if old['dimension']==2:
            counts=histogram2d(xy,grid['extent'],grid['bins']);fixed=revised(grid,counts)
        else:
            assert grid['total_points_binned']==len(xy)
            fixed=dict(grid,clipping_precision='Existing3D routine clips against FP64 vector bounds;mass conservation already enforced.')
        assert fixed['total_points_binned']==len(xy)
        grids.append(fixed)
        differences.append(dict(bins=grid['bins'],previous_rows_binned=grid['total_points_binned'],
            corrected_rows_binned=fixed['total_points_binned'],recovered_rows=len(xy)-grid['total_points_binned'],
            previous_fog=grid['fog'],corrected_fog=fixed['fog'],fog_change=fixed['fog']-grid['fog'],
            previous_peak=grid['peak_bin_count'],corrected_peak=fixed['peak_bin_count']))
    write(output(p),dict(status='complete',previous_report=bind(p),coordinates=old['coordinates'],density=old['density'],
        source_universe=old['source_universe'],reference_count=len(xy),dimension=old['dimension'],
        collapse=old['collapse'],fog=grids,legacy_fog=old['fog'],differences=differences,
        all_input_mass_preserved=True,qualification=bind(qual),
        interpretation='Corrected clipping precision restores the documented edge-clipped histogram mass. Both historical andcorrected values are retained. Extents,bin counts,threshold andstrict comparison are unchanged. No metric is promoted to a model-selection gate.',
        source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':{'qualify':qualify,'run':run}[sys.argv[1]](*sys.argv[2:])
