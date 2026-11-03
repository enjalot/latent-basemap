"""Original M1 saved-map turnover and descriptive overview footprints."""
from pathlib import Path
import sys,time,traceback,math
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_m1_cohorts_v1 import array
from .owner_m1_profiles_v1 import summary
from .owner_p1_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle


def neighbors(a,b):
    counts_a=a['map_top15_returned_count'];counts_b=b['map_top15_returned_count']
    aa=a['map_top15_reference_ids'];bb=b['map_top15_reference_ids']
    common=np.empty(len(aa),np.int64);union=np.empty(len(aa),np.int64)
    for row in range(len(aa)):
        left=set(aa[row,:counts_a[row]].tolist());right=set(bb[row,:counts_b[row]].tolist())
        common[row]=len(left&right);union[row]=len(left|right)
    return dict(common=common,union=union,first_returned=counts_a,second_returned=counts_b,
        lost_from_first=counts_a-common,gained_in_second=counts_b-common,
        turnover_fraction_of_15=1-common/15,
        jaccard=np.divide(common,union,out=np.full(len(aa),np.nan),where=union>0))


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True)
    start=time.monotonic();guard=threadpool_limits(1)
    try:
        source=read(spec['source_result'])['result'];train=read(spec['training_projection_result'])['result']
        evaluation=read(spec['evaluation_projection_result'])['result'];routes=read(spec['routing_result'])['result']
        footprints=read(spec['exposure_result'])['result']['root_chart_footprints']
        records={}
        for panel in ('clean','fitted','unseen_fitted'):
            profiles=read(spec['profile_results'][panel])['result']['profiles']
            root=unbundle(profiles['root-E32-scale-u161551']['profile'])
            restricted=unbundle(profiles['E-root-under-E-native-top1']['profile'])
            masks={k:array(v) for k,v in routes['panels'][panel]['masks'].items()}
            cases={}
            for head in ('E-scale','E-radial','H-log','H-tangent'):
                current=unbundle(profiles['chart-'+head+'-u16384']['profile'])
                for label,control in [('same-common-E-view',restricted),('global-overview',root)]:
                    name=head+'-versus-'+label;values=neighbors(control,current)
                    folder=out/'retained'/panel/name;folder.mkdir(parents=True)
                    write(folder/'arrays.json',bundle(folder/'arrays.npz',values))
                    cases[name]=dict(arrays=bind(folder/'arrays.json'),
                        cohorts={c:{k:summary(v[mask]) for k,v in values.items()} for c,mask in masks.items()},
                        scope='Stable-ID selected exact map top15 set turnover; actual emitted FP32 coordinates, whole-family exclusions. This deterministic-prefix diagnostic is distinct from fractional tied-neighbor quality. Same-common-E-view isolates map geometry; global-overview includes eligibility change.')
            records[panel]=cases
        # Membership disagreement is across fixed metrics, not time or arrival order.
        memberships={};metric_names=('E-native','radial-native','H-native','H-flat','H-scaled')
        for role in ('train','reference_clean','dev','fitted_A'):
            views={name:array(routes['routes'][role][name]['top3']) for name in metric_names}
            memberships[role]={}
            for name in metric_names[1:]:
                a,b=views['E-native'],views[name]
                common=(a[:,:2,None]==b[:,None,:2]).sum((1,2))
                memberships[role][name]=dict(rows=len(a),top1_different=int((a[:,0]!=b[:,0]).sum()),
                    top2_set_different=int((common<2).sum()),mean_top2_common=float(common.mean()),
                    scope='Cross-metric membership disagreement against common E; top2 has no fitted overlapping coordinate product.')
        training_root=array(train['projection']['E32-scale']['root']).astype(np.float64)
        prototype_positions=array(source['prototypes']['positions'])
        markers=training_root[prototype_positions]
        lower=np.array([x['minimum'] for x in footprints]);upper=np.array([x['maximum'] for x in footprints])
        center=training_root.mean(0);radius=math.sqrt(float(np.mean(np.sum((training_root-center)**2,axis=1))))
        markers_record={};coverage={}
        for role in ('train','reference_clean','dev','fitted_A'):
            data=train if role=='train' else evaluation['roles'][role]
            root=array(data['projection']['E32-scale']['root']).astype(np.float64);charts=array(data['charts'])
            delta=root-markers[charts];distance=np.sqrt(np.sum(delta*delta,axis=1))
            cells={}
            for chart in range(16):
                selected=charts==chart
                cells[str(chart)]=dict(rows=int(selected.sum()),distance_to_training_prototype_marker=summary(distance[selected]),
                    distance_over_training_root_rms=summary(distance[selected]/radius) if radius>0 else None)
            markers_record[role]=cells
            contain=np.all((root[:,None,:]>=lower[None])&(root[:,None,:]<=upper[None]),axis=2)
            own=contain[np.arange(len(root)),charts];other=contain.sum(1)-own
            coverage[role]=dict(rows=len(root),box_incidence_count=int(contain.sum()),own_box_outside=int((~own).sum()),
                unrelated_box_incidence_count=int(other.sum()),boxes_per_point=summary(contain.sum(1)),
                unrelated_boxes_per_point=summary(other),scope='All16 fixed training-member 3D AABBs, inclusive boundaries. Incidence weighting, not unique-query routing error or an arbitrary viewport selector. Bounds materialized after fits under the original training-only descriptive rule; no outcome tuning.')
        overlaps=[]
        for a in range(16):
            for b in range(a+1,16):
                intersection=float(np.prod(np.maximum(0,np.minimum(upper[a],upper[b])-np.maximum(lower[a],lower[b]))))
                va=float(np.prod(upper[a]-lower[a]));vb=float(np.prod(upper[b]-lower[b]));u=va+vb-intersection
                overlaps.append(dict(first=a,second=b,intersection_volume=intersection,union_volume=u,
                    intersection_over_union=intersection/u if u>0 else None))
        write(out/'result.json',dict(status='complete',result=dict(neighbor_turnover=records,
            membership_disagreement=memberships,marker_dispersion=markers_record,
            markers=markers.tolist(),training_root_rms=radius,footprint_incidence=coverage,AABB_pair_overlaps=overlaps,
            scientific=spec['scientific'],profiles={p:bind(v) for p,v in spec['profile_results'].items()},
            routing=bind(spec['routing_result']),scope='Original seams/turnover/footprint diagnostics on all original panels and fixed common E views. No adjacent overlapping chart-head product exists: same-point sibling seams are N/A, not zero. No interpolated views or arbitrary camera/viewport performance tested. Descriptive readouts preserve all original quality gates.'),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
