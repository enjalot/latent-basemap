"""Saved M1 exposure, common-chart linear capacity and same-frame navigation."""
from pathlib import Path
import sys,time,traceback,math
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_m1_cohorts_v1 import array
from .owner_m1_profiles_v1 import summary
from .owner_r4_assets_v1 import save_array
from .owner_r4_truth_v1 import bundle


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);start=time.monotonic();guard=threadpool_limits(1)
    try:
        source=read(spec['source_result'])['result'];train=read(spec['training_projection_result'])['result'];evaluation=read(spec['evaluation_projection_result'])['result'];root=read(spec['root_result'])['result'];heads=read(spec['head_result'])['result'];local=read(spec['local_graph_result'])['result'];charts=array(train['charts']);ids=array(source['roles']['ids']);families=array(source['roles']['families']);left=array(source['graph_arrays']['left']);right=array(source['graph_arrays']['right']);weight=array(source['graph_arrays']['weight']).astype(np.float64);members=np.bincount(charts,minlength=16);exposures={};zero_pairs={}
        if root['successful_updates_each']!=161551 or heads['successful_updates_each']!=16384:raise ValueError('Complete original7fits required')
        eligible=(charts[left]==charts[right]);positive_eligible=np.zeros(len(ids),bool);positive_eligible[left[eligible]]=True;positive_eligible[right[eligible]]=True
        endpoint_mass=np.bincount(left,weights=weight,minlength=len(ids))+np.bincount(right,weights=weight,minlength=len(ids));mass=save_array(out/'retained/original-graph-endpoint-mass.npy',endpoint_mass)
        for stage,fit,updates in [('global',root,161551),('chart',heads,16384)]:
            ex=fit['exposure'];pos=array(ex['positive_endpoint_counts']);neg=array(ex['negative_endpoint_counts']);edge=array(ex['edge_counts']);seen=pos>0
            if int(pos.sum())!=2*1638*updates or int(neg.sum())!=2*14746*updates or int(edge.sum())!=1638*updates:raise AssertionError('Accepted exposure counts do not match complete horizon')
            if stage=='chart' and np.any(edge[~eligible]>0):raise AssertionError('Chart supervision crossed commonEchart')
            cells={}
            for j in range(16):
                mask=charts==j;pe=mask&positive_eligible;den=int(pe.sum());observed=int((pe&seen).sum());retained=(charts[left]==j)&eligible;cells[str(j)]=dict(members=int(mask.sum()),positive_eligible=den,positive_eligible_fraction_allmembers=den/int(mask.sum()) if mask.any() else None,actually_seen_positive_eligible=observed,exposure_fraction_positive_eligible=observed/den if den else None,positive_eligible_gate_95pct=observed/den>=.95 if den else None,seen_positive_allmembers=int((seen&mask).sum()),zero_positive_eligible=den==0,retained_original_edges=int(retained.sum()),retained_original_weight=math.fsum(weight[retained]))
            exposures[stage]=dict(successful_updates_each=updates,attempts=fit.get('attempts',fit.get('attempted_updates_each')),skips=fit.get('skips',fit.get('skipped_updates')),accepted_event_chain=fit['event_chain'],same_event_scope='All3roots share one global tape; all4heads share one separate chart tape.',positive_endpoints_total=int(pos.sum()),negative_endpoints_total=int(neg.sum()),distinct_positive_records=int(seen.sum()),distinct_positive_families=len(np.unique(families[seen])),support_rows=len(ids),global_positive_fraction=float(seen.mean()),global_gate_95pct=float(seen.mean())>=.95,positive_edge_records_seen=int((edge>0).sum()),original_edge_records=len(weight),original_weight=source['alias_audit']['total_weight_fsum'],seen_original_weight=math.fsum(weight[edge>0]),common_charts=cells,scope='Insufficientexposure leavesgeometrysupportunresolved, notcurvature-familyrejection.')
        # Exact numeric equality at canonical inference; does not impersonate AMP training forwards.
        maps={f'root-{arm}':array(record['root']) for arm,record in train['projection'].items()}
        maps.update({f'head-{name}':array(rec['raw']) for name,rec in heads['displayed']['train'].items()})
        for name,y in maps.items():
            count=0;weighted=[];different_family=0;self_count=0
            for first in range(0,len(left),131072):
                a=left[first:first+131072];b=right[first:first+131072];mask=np.all(y[a]==y[b],axis=1)
                if name.startswith('head-'):mask &= eligible[first:first+131072]
                count+=int(mask.sum());weighted.append(math.fsum(weight[first:first+131072][mask]));different_family+=int((mask&(families[a]!=families[b])).sum());self_count+=int((mask&(a==b)).sum())
            zero_pairs[name]=dict(zero_original_directed_records=count,zero_original_weight=math.fsum(weighted),different_family_zero_records=different_family,self_records=self_count,eligible_original_records=int(eligible.sum()) if name.startswith('head-') else len(left),scope='ExactcanonicalFP32rawoutputequalitiesonoriginalpositivegraph; evaluation precision, not actualAMPtraining zero-derivative frequency.')
        del maps;alignment=array(source['preparation_orders']['alignment-rows']);flatten={};frame_audits={}
        for head in ('E_scale','E_radial','H_log','H_tangent'):
            wide=array(train['features_FP64'][head]);actual=array(train['features'][head]);raw=array(heads['displayed']['train'][head]['raw']);frames=array(heads['frames'][head]);cells={};fa={}
            for j in range(16):
                pos=alignment[charts[alignment]==j][:4096];f=out/'retained'/head/f'chart{j}';f.mkdir(parents=True);x=wide[pos];singular=np.linalg.svd(x-x.mean(0),compute_uv=False) if len(pos) else np.empty(0);energy=float(np.sum(singular**2));residual=float(np.sum(singular[3:]**2));cast=actual[pos].astype(np.float64)-x;cells[str(j)]=dict(alignment_positions=save_array(f/'alignment-positions.npy',pos),rows=len(pos),singular_values=singular.tolist(),total_centered_energy=energy,best_rank3_residual_energy=residual,residual_fraction=residual/energy if energy>0 else None,zero_total_variance=energy==0,FP32_cast_absolute_error=summary(np.abs(cast).ravel()),FP32_cast_squared_error=float(np.sum(cast*cast)))
                y=raw[pos].astype(np.float64);sy=np.linalg.svd(y-y.mean(0),compute_uv=False) if len(pos) else np.empty(0);rank=int((sy>max(len(pos),3)*np.finfo(np.float64).eps*sy[0]).sum()) if len(sy) and sy[0]>0 else 0;fa[str(j)]=dict(rows=len(pos),support_below256=len(pos)<256,centered_raw_head_rank=rank,rank_below2=rank<2,actual_scale=float(frames[j,0]),actual_rotation_determinant=float(np.linalg.det(frames[j,1:10].reshape(3,3))),actual_frame=frames[j].tolist(),fallback_from_rank_or_no_members=rank<2,scope='Actualfrozenproperframe; nonpositivecomputedfit-scale fallback is separatelyidentified by producer/recomputation if it occurs.')
            flatten[head]=cells;frame_audits[head]=fa
        # Common E root is the registered physical frame for every head.
        navigation={};footprints=[];trainroot=array(train['projection']['E32-scale']['root']);refroot=array(evaluation['roles']['reference_clean']['projection']['E32-scale']['root']).astype(np.float64);center=np.array([math.fsum(refroot[:,j])/len(refroot) for j in range(3)]);parent_radius=math.sqrt(math.fsum(np.sum((refroot-center)**2,axis=1))/len(refroot));den=max(parent_radius,1e-6)
        for j in range(16):
            x=trainroot[charts==j];footprints.append(dict(chart=j,training_members=len(x),minimum=x.min(0).tolist() if len(x) else None,maximum=x.max(0).tolist() if len(x) else None,scope='Descriptive trainingpoint cloud bounds; no regionentry selection or quality guarantee. Materializedafterfits fromfixedtrainingmembers.'))
        for role in ('dev','fitted_A','reference_clean'):
            root_values=array(evaluation['roles'][role]['projection']['E32-scale']['root']).astype(np.float64);membership=array(evaluation['roles'][role]['charts']);navigation[role]={}
            for head in ('E_scale','E_radial','H_log','H_tangent'):
                display=array(heads['displayed'][role][head]['display']).astype(np.float64);movement=np.sqrt(np.sum((display-root_values)**2,axis=1));f=out/'retained'/role/head;f.mkdir(parents=True);write(f/'movement.json',bundle(f/'movement.npz',dict(distance=movement,distance_over_parent_radius=movement/den,common_E_chart=membership)));navigation[role][head]=dict(arrays=bind(f/'movement.json'),absolute=summary(movement),normalized=summary(movement/den),parent_radius=parent_radius,normalization_floor=1e-6,commonframe='NativefinalE32scale rootframe for allheads',sibling_overlap_seams='N/A: registeredtop1,nooverlap',cross_arm_native_root_displacement='N/A: unalignedglobalrootframes',interpolated_views='Notproduced orclaimed')
        write(out/'result.json',dict(status='complete',result=dict(exposure=exposures,original_graph_endpoint_mass=mass,zero_positive_pairs=zero_pairs,flattening=flatten,frame_audits=frame_audits,navigation=navigation,root_chart_footprints=footprints,scientific=spec['scientific'],root_result=bind(spec['root_result']),heads=bind(spec['head_result']),local_graph=bind(spec['local_graph_result']),scope='Completeoriginalexposure, training-onlyrank3residuals, actualcast diagnostics andsameframeroot-to-chartmovement. Intrinsicradius/geometrypairs, neighbor-turnover andserving remain separate; nofamilyrejection/promotion.'),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise
if __name__=='__main__':main(sys.argv[1])
