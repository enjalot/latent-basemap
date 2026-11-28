"""Real frozen-window fit replay before stronger-backbone production admission."""
import os
import copy
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now
from depth_backbone_math import PREFIX, UPY, N, NREF, Q, PANELS, PAIRS, Inputs, columns, bytes_guard, original_inputs, nested_routes, full_costs
from depth_backbone_math import compact_write as write
from depth_backbone_place import fit_place_job
from layout import partition
from depth_wide_math import qualify as qualify_scores


def cost_fixtures(a,out):
    from audit_depth_backbone import verify_costs
    key='openalex-2d';root=out/'synthetic-cost-fixture';root.mkdir()
    old_maps=a.receipt(H/'depth-resolution-maps-v1'/key)
    windows=[dict(fit_and_placement=dict(fit=w['fit'],placement_seconds=1.25)) for w in old_maps['windows']]
    write(root/'window-receipts.json',windows)
    parent=a.receipt(H/'backbone-hierarchy-flat-v1'/key)['fit']
    main=dict(parent_fit=parent,sum_placement_seconds=80.,graph_source_seconds=7.,placement_source_seconds=9.,
              files={'window-receipts.json':sha(root/'window-receipts.json')})
    checks=[]
    for population in ['main','wide','retained']:
        legacy=a.receipt(H/('depth-wide-evaluation-v1' if population=='wide' else 'depth-resolution-evaluation-v1')/key)
        data=dict(nref=NREF if population=='wide' else 217782 if population=='retained' else N,
                  main=main,mainroot=root,legacy=legacy,legacy_scores={},
                  local=dict(sum_placement_seconds=3.5,source_seconds=2.5) if population=='wide' else None)
        costs=full_costs(a,population,'openalex',2,data)
        count=verify_costs(a,population,'openalex',2,data,dict(full_recipe_costs=costs));rejected=[]
        corruptions=([('new_policy','fit_calls',1),('new_policy','fit_row_epochs',150*N),
                      ('new_policy','isolated_end_to_end_wall_seconds',0),('new_policy','reference_coordinate_route_bytes',1)]
                     + ([('retained_incumbent','fit_row_epochs',0)] if population=='retained' else []))
        for label,field,value in corruptions:
            corrupt=copy.deepcopy(costs);corrupt[label][field]=value
            try:verify_costs(a,population,'openalex',2,data,dict(full_recipe_costs=corrupt))
            except AssertionError:rejected.append(dict(recipe=label,field=field))
            else:raise AssertionError('Corrupt full recipe cost escaped independent audit')
        checks.append(dict(population=population,independent_cost_cells=count,corruptions_rejected=rejected))
    return dict(scope='Synthetic timing/assembly fixtures built from real inherited fit records; not observed new-backbone costs or quality.',cases=checks)


def run():
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);a=Inputs();release=Path(__file__).parent
    intent=read(H/(PREFIX+'intent-v1.json'));write(out/'intent.json',intent)
    assert intent['pairs']==[dict(candidate=c,control=k) for c,k in PAIRS]
    for population in ['main','wide','retained']:assert len(columns(population))==intent['inference'][population+'_family_size']
    write(out/'space-admission.json',bytes_guard(qualification=True))
    a.bind(H/(PREFIX+'implementation-contract-v1.json'))
    a.bind(H/'campaign-closeout-resource-amendment-v1.json')
    a.bind(H/'depth-backbone-alignment-amendment-v1.json')
    for filename in ['scaled_local_maps.py','layout.py','projection.py','profiles.py','source_search.py',
                     'depth_resolution_math.py','depth_wide_place.py','score_math.py','followup_stats.py','inference.py']:
        assert sha(release/filename)==sha(H/'code-v133'/filename)
        a.bind(H/'code-v133'/filename,sha(release/filename))
    records=[]
    mp.set_executable(UPY)
    with ProcessPoolExecutor(max_workers=1,mp_context=mp.get_context('spawn')) as pool:
        for name in PANELS:
            for dimension in [2,3]:
                key=f'{name}-{dimension}d';parent=H/'backbone-hierarchy-parents-v1'/key
                old_parent=a.array(parent,'parent263.f32.npy')
                old_windows=H/'depth-resolution-parents-v1'/key
                ids=a.array(old_windows,'w00-ids.i32.npy')
                source=H/'depth-resolution-source-v1'/key/'w00'
                nn=a.array(source,'neighbors.i32.npy');cos=a.array(source,'cosine.f64.npy')
                positions=a.array(source,'assigned-positions.i32.npy')
                selected=np.unique(np.linspace(0,len(positions)-1,min(12,len(positions))).astype(int))
                placement_nn=a.array(source,'nearest.i32.npy')[selected]
                placement_cos=a.array(source,'support-cosine.f64.npy')[selected]
                raw,projected,record=pool.submit(fit_place_job,old_parent[ids],nn,cos,placement_nn,placement_cos,dimension,0).result()
                old_maps=H/'depth-resolution-maps-v1'/key;maps=a.receipt(old_maps)
                expected_raw=a.array(old_maps,'w00-raw.f32.npy',maps)
                expected_points=a.array(H/'depth-resolution-evaluation-v1'/key,'per-view64-raw.f32.npy')[positions[selected]]
                np.testing.assert_array_equal(raw,expected_raw);np.testing.assert_array_equal(projected,expected_points)
                previous=maps['windows'][0]
                alignment_error=0.
                for field in ['scale','rotation','offset']:
                    np.testing.assert_allclose(record['alignment'][field],previous['alignment'][field],atol=1e-13,rtol=0)
                    alignment_error=max(alignment_error,float(np.max(np.abs(np.asarray(record['alignment'][field])-np.asarray(previous['alignment'][field])))))
                tr=record['alignment']
                aligned=tr['scale']*raw.astype(np.float64)@np.asarray(tr['rotation'])+np.asarray(tr['offset'])
                old_aligned=a.array(old_maps,'w00-aligned.f64.npy',maps)
                np.testing.assert_allclose(aligned,old_aligned,atol=1e-12,rtol=0)
                for field,value in previous['fit'].items():
                    if field!='seconds':assert record['fit'][field]==value
                data=original_inputs(a,name,dimension);owner,pieces=partition(data['parent'],children=64)
                ancestor,_=partition(data['parent'],children=16);np.testing.assert_array_equal(owner//4,ancestor)
                route,votes=nested_routes(owner,data['global_neighbors'])
                assert len(route)==N+Q and len(pieces)==64 and all(len(p['core'])==4096 and len(p['ids'])==6144 for p in pieces)
                records.append(dict(name=name,dimension=dimension,old_graph_and_fit_window=0,
                                    full6144row_raw_fit_bitexact=True,training_alignment_bitexact=record['alignment']==previous['alignment'],
                                    maximum_alignment_parameter_error=alignment_error,
                                    maximum_aligned_training_coordinate_error=float(np.max(np.abs(aligned-old_aligned))),
                                    worker_environment=record['worker_environment'],
                                    actual_old_projection_rows_bitexact=len(selected),new_parent_shape=list(data['parent'].shape),
                                    new_parent_partition_and_route_shapes_qualified=True,replay_fit_seconds=record['fit']['seconds'],
                                    replay_placement_seconds=record['placement_seconds']))
    cost_checks=cost_fixtures(a,out)
    write(out/'bindings.json',a.bindings)
    write(out/'summary.json',dict(status='complete',utc=now(),seconds=time.monotonic()-tick,cases=records,
                                  actual_source_to_UPY_IPC=True,worker_python=UPY,complete_raw_fit_coordinates_checked=sum(6144*r['dimension'] for r in records),
                                  old_projection_rows_checked=sum(r['actual_old_projection_rows_bitexact'] for r in records),
                                  geometric_score_fixtures=qualify_scores(),cost_fixtures=cost_checks,release_manifest_sha256=sha(release/'manifest.json'),
                                  intent_sha256=sha(H/(PREFIX+'intent-v1.json')),
                                  implementation_contract_sha256=sha(H/(PREFIX+'implementation-contract-v1.json')),
                                  bindings_sha256=sha(out/'bindings.json'),verified_bindings=len(a.bindings),artifact_bytes=bytes_guard(),
                                  new_quality_read=False,new_parent_fits=0,qualification_replay_fit_calls=8,
                                  scope='Actual8window replay through new fit/placement IPC job function, unchanged math kernels and training-only413parent partition preflight. Full production source accuracy gates remain mandatory.'))


if __name__=='__main__':
    with threadpool_limits(limits=2):run()
