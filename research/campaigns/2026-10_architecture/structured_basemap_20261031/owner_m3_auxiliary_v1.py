"""All original M3 bounded2048 calibration co-ranking diagnostics."""
from pathlib import Path
import gc
import sys
import time
import traceback
from .durable_common import bind,checked,read,write
from .owner_m3_final_projection_v1 import completed


def run(spec,out,np):
    from .owner_r4_truth_v1 import bundle
    from .architecture_truth_v1 import ordered_distances
    from .m3_bounded_geometry_v1 import metrics
    data,source_binding=completed(**spec['evaluation_source'])
    inherited=read(checked(spec['source_auxiliary_cost']))
    if inherited['status']!='complete' or inherited['result']['dataset']!=spec['dataset']:
        raise ValueError('Completed original same-source auxiliary cost required')
    old=inherited['result']['source_arrays']
    def array(b):return np.load(checked(b),allow_pickle=False)
    x=array(data['roles']['calibration']['canonical'])[:2048]
    ids=array(data['roles']['calibration']['ids'])[:2048]
    families=array(data['roles']['calibration']['families'])[:2048]
    if (not np.array_equal(x.view(np.uint32),array(old['calibration2048']).view(np.uint32))
            or not np.array_equal(ids,array(old['ids2048']))
            or not np.array_equal(families,array(old['families2048']))):
        raise ValueError('Auxiliary source distance reuse is not exact')
    source_distance=array(old['source_distances2048'])
    if source_distance.shape!=(2048,2048) or len(np.unique(families))!=2048:
        raise ValueError('Original2048 distinct calibration families required')
    records={}
    for producer in spec['projections']:
        placed,placement_binding=completed(**producer)
        for name,record in placed['records'].items():
            if record['dataset']!=spec['dataset']:continue
            if record['evaluation_source']!=source_binding:
                raise ValueError('Auxiliary projection population differs')
            y=array(record['coordinates']['calibration'])[:2048]
            t=time.monotonic();result=metrics(source_distance,ordered_distances(y,y),ids)
            elapsed=time.monotonic()-t
            folder=out/'retained'/record['arm'];folder.mkdir()
            write(folder/'metrics.json',bundle(folder/'metrics.npz',result))
            records[name]=dict(model=record['model'],projection=placement_binding,
                coordinates=record['coordinates']['calibration'],metrics=bind(folder/'metrics.json'),
                elapsed_seconds=elapsed)
            write(out/'progress.json',dict(completed=list(records)))
            del result,y;gc.collect()
    if set(records)!={spec['dataset']+'-'+arm for arm in ('O6','A2','M256','F0')}:
        raise ValueError('Original four-map auxiliary roster incomplete')
    return dict(dataset=spec['dataset'],records=records,source=source_binding,
        source_distance=old['source_distances2048'],source_distance_reuse=spec['source_auxiliary_cost'],
        source_reuse_scope='Exact canonical bits/IDs/families and original orderedFP64 distance array; historical production cost remains inherited, new checks and map geometry charged here.',
        scope='Original2048 calibration panel, K15/50/100/250/500, QNX/RNX/trustworthiness/continuity and exact tie counts. Stable(distance,ID) applies only here. Not full1M quality or a utility gate.')


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);start=time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        np,torch,guard=environment(spec);result=run(spec,out,np)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
