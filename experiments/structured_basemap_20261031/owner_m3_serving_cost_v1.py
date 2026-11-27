"""Unadmitted remaining candidate placement cost on saved qualification models.

The GPU produces full reference coordinates; a separate CPU task measures its
exact rank/index consumers. These are pilot costs, not scientific endpoints.
"""
from pathlib import Path
import gc
import os
import subprocess
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def child(request_path):
    request=read(request_path);spec=read(request['spec']);out=Path(spec['output'])
    from .owner_m3_fast_cost_v4 import configure
    configure(out)
    from .owner_p4_worker_v1 import environment
    np,torch,guard=environment(spec)
    from .sources import Source
    from .p1_pipeline_v1 import clamp_known_import_effects
    from .m3_serving_v1 import load, project
    from . import m3_incumbent_v1 as incumbent
    t=time.monotonic();science=read(checked(spec['scientific']))
    if request['arm']=='F0':
        model=incumbent.load(science['incumbents'][request['dataset']],request['dataset']);project=incumbent.project
    else:model=load(request['model'],request['arm'])
    source=Source(request['dataset'])
    extra,_=clamp_known_import_effects()
    try:
        actual=project(model,source.role('calibration',32))
        expected=np.load(checked(request['expected']),allow_pickle=False)
        if not np.array_equal(actual,expected):raise AssertionError('Fresh stored-source/PCA placement differs')
        checked_ns=time.monotonic_ns()
        write(request['result'],dict(exact=True,rows=32,first_checked_monotonic_ns=checked_ns,
            inner_model_source_and_output_seconds=time.monotonic()-t,
            source_read_seconds=source.read_seconds,source_PCA_seconds=source.pca_seconds,
            scope='One new interpreter with GPU model load, verified stored-source/PCA and first checked output. OS disk cache uncontrolled; compiled kernel cache inherited from parent task.'))
    finally:source.close()


def run(spec,spec_path,out,np,torch):
    from .sources import Source
    from .p1_pipeline_v1 import clamp_known_import_effects
    from .owner_r4_truth_v1 import CanonicalRows
    from .owner_r4_assets_v1 import save_array
    from .m3_serving_v1 import load, project
    from . import m3_incumbent_v1 as incumbent
    arms=spec.get('arms', ['O6','A2','M256','F0'])
    if not arms or any(a not in ('O6','A2','M256','F0') for a in arms):raise ValueError('Declared original cost roster required')
    pilot=None
    if any(a!='F0' for a in arms):
        pilot=read(checked(spec['native_cost']))
        if pilot['status']!='complete' or not pilot['result']['complete_six_arm_cost']:
            raise ValueError('Full native six-arm cost/replay result required')
    source_record=read(checked(spec['source_result']))['result']['datasets']
    science=read(checked(spec['scientific']));results={}
    for dataset in ('openalex','monet'):
        producer=read(checked(source_record[dataset]['producer']))['result']
        cache_binding=producer['source_cache_result'];cache=read(checked(cache_binding))['result']
        source=Source(dataset);extra,_=clamp_known_import_effects();reference=None
        try:
            reference=CanonicalRows(cache['canonical']['reference_clean'])
            original=source.role('calibration',32)
            t=time.monotonic();canonical=np.array(original[np.arange(32)],np.float32,copy=True)
            source_seconds=time.monotonic()-t
            for arm in arms:
                key=dataset+'-'+arm;folder=out/'retained'/key;folder.mkdir()
                record=(dict(model=science['incumbents'][dataset]['model']) if arm=='F0' else pilot['result']['records'][key])
                t=time.monotonic()
                if arm=='F0':model=incumbent.load(science['incumbents'][dataset],dataset);placement=incumbent.project
                else:model=load(record['model'],arm);placement=project
                torch.cuda.synchronize()
                load_seconds=time.monotonic()-t
                t=time.monotonic();qm=placement(model,canonical);torch.cuda.synchronize()
                canonical_seconds=time.monotonic()-t
                expected=save_array(folder/'calibration32.npy',qm)
                t=time.monotonic();rm=placement(model,reference);torch.cuda.synchronize()
                projection_seconds=time.monotonic()-t
                ref_binding=save_array(folder/'reference1M.npy',rm)
                checks={}
                for label,index in [('singleton',np.asarray([0])),('reordered',np.arange(31,-1,-1)),
                                    ('duplicates',np.asarray([0,0,7,7,31,31])),('empty',np.empty(0,np.int64))]:
                    actual=placement(model,canonical[index])
                    if not np.array_equal(actual,qm[index]):raise AssertionError('Canonical point composition changed: '+label)
                    checks[label]=True
                # Retire parent device state before the new interpreter; no
                # overlapping parent model is part of the served product.
                del model,rm;gc.collect();torch.cuda.empty_cache()
                request=folder/'fresh-request.json';response=folder/'fresh-result.json'
                write(request,dict(spec=str(spec_path),dataset=dataset,arm=arm,model=record['model'],expected=expected,result=str(response)))
                before=time.monotonic_ns()
                with (folder/'fresh.log').open('w') as log:
                    subprocess.run([sys.executable,'-B','-m',spec['worker_module'],'--child',str(request)],
                        stdout=log,stderr=subprocess.STDOUT,check=True,timeout=90,
                        pass_fds=(int(os.environ['BASEMAP_GPU_LEASE_FD']),))
                after=time.monotonic_ns();fresh=read(response)
                results[key]=dict(model=record['model'],cache=cache_binding,
                    calibration_ids=save_array(folder/'calibration-ids.npy',np.asarray(original.ids,np.int64)),
                    calibration_coordinates=expected,reference_coordinates=ref_binding,
                    parent_source32_seconds=source_seconds,model_load_seconds=load_seconds,
                    canonical32_seconds=canonical_seconds,canonical_full1M_seconds=projection_seconds,
                    point_composition_exact=checks,fresh=bind(response),
                    inclusive_first_checked_seconds=(fresh['first_checked_monotonic_ns']-before)/1e9,
                    entire_child_seconds=(after-before)/1e9)
                write(out/'progress.json',dict(completed=list(results),records=results))
        finally:
            if reference is not None:reference.close()
            source.close()
    return dict(records=results,production_authorized=False,candidate_quality=False,
        scope='Explicit original cost subset below: disposable160-update candidate pilots and/or authentic F0 incumbents. Full1M placement and actual stored-source/PCA fresh-process first-output costs. Original full scientific/consumer rosters remain mandatory.', completed_maps=list(results),
        pending=['Exact CPU rank/severity/inverse/index cost on these actual pilot coordinates',
                 'Remaining mechanism/consumer forecast','Late-sized checkpoint and complete combined forecast'])


def main(path):
    spec_path=Path(path).resolve();spec=read(path);out=Path(spec['output'])
    (out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    from .owner_m3_fast_cost_v4 import configure
    configure(out);start=time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        np,torch,guard=environment(spec);result=run(spec,spec_path,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':
    if sys.argv[1]=='--child':child(sys.argv[2])
    else:main(sys.argv[1])
