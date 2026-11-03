"""Complete M1 final displayed-map index construction and six-budget search."""
from pathlib import Path
import gc,pickle,sys,time,traceback
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .architecture_rank_v1 import _expanded_radius
from .owner_m1_cohorts_v1 import array
from .owner_p1_profiles_v1 import unbundle
from .owner_m2_payload_cost_v1 import groups
from .owner_r4_truth_v1 import bundle


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    start=time.monotonic();guard=threadpool_limits(1)
    try:
        source=read(spec['evaluation_source_result'])['result'];evaluation=read(spec['evaluation_projection_result'])['result']
        heads=read(spec['head_result'])['result'];routes=read(spec['routing_result'])['result']
        profiles=read(spec['profile_result'])['result']['profiles'];science=read(checked(spec['scientific']))
        qi,qf=[array(source['roles']['dev'][k]) for k in ('ids','families')]
        ri,rf=[array(source['roles']['reference_clean'][k]) for k in ('ids','families')]
        if len(qi)!=4096 or len(ri)!=1000000:raise ValueError('Full original clean panel required')
        budgets=[15,250,2000,100,1000,10000];records={};indexes={}
        for definition in science['source_truth_and_scoring']['display_maps']:
            name=definition['id']
            if definition.get('update')==80776:continue
            if definition.get('alias_of'):
                alias=definition['alias_of'];records[name]=dict(alias_of=alias,index_bundle=alias,definition=definition,scope='Exact logical alias, no repeated construction or storage charge.');continue
            begin=time.monotonic();q= evaluation['roles']['dev'];r=evaluation['roles']['reference_clean']
            if definition['kind']=='actual_FP32_3D_global_root':
                arm=definition['producer'];qm=array(q['projection'][arm]['root']);rm=array(r['projection'][arm]['root']);qc=np.zeros(len(qi),np.int32);rc=np.zeros(len(ri),np.int32)
            elif definition['kind']=='actual_FP32_3D_framed_chart':
                head=definition['head'].replace('-','_');qm=array(heads['displayed']['dev'][head]['display']);rm=array(heads['displayed']['reference_clean'][head]['display'])
                qc=array(routes['routes']['dev']['E-native']['top3'])[:,0];rc=array(routes['routes']['reference_clean']['E-native']['top3'])[:,0]
            else:
                arm='E32-scale' if definition['kind']=='isolated_eligibility_with_fixed_final_E_root_coordinates' else definition['root'].rsplit('-u',1)[0]
                qm=array(q['projection'][arm]['root']);rm=array(r['projection'][arm]['root']);metric=name.split('-under-',1)[1].rsplit('-top1',1)[0]
                qc=array(routes['routes']['dev'][metric]['top3'])[:,0];rc=array(routes['routes']['reference_clean'][metric]['top3'])[:,0]
            indices={owner:(pos,cKDTree(rm[pos].astype(np.float64),leafsize=16,copy_data=True,balanced_tree=True,compact_nodes=True)) for owner,pos in groups(rc)}
            build=time.monotonic()-begin;p=out/'scratch'/(name+'.pkl');begin=time.monotonic()
            with p.open('xb') as f:pickle.dump(indices,f,protocol=5)
            serialized_seconds=time.monotonic()-begin;record=dict(**bind(p),bytes=p.stat().st_size);del indices;gc.collect();begin=time.monotonic()
            with p.open('rb') as f:indices=pickle.load(f)
            reload=time.monotonic()-begin;family_counts={}
            for owner,(pos,tree) in indices.items():
                f,n=np.unique(rf[pos],return_counts=True);family_counts[owner]=dict(zip(f.tolist(),n.tolist()))
            times=np.zeros((len(qi),6));returned=np.zeros((len(qi),6),np.int64);boundaries=np.zeros((len(qi),6),np.int64);payload=np.zeros(len(qi),np.int64);top=np.full((len(qi),15),-1,np.int64)
            for row in range(len(qi)):
                owner=int(qc[row]);pos,tree=indices[owner];excluded=family_counts[owner].get(int(qf[row]),0);payload[row]=len(pos)-excluded
                query=qm[row].astype(np.float64)
                for col,budget in enumerate(budgets):
                    begin=time.monotonic();count=min(budget,int(payload[row]));k=min(count+excluded,len(pos))
                    if count and k:
                        d,_=tree.query(query,k=k,workers=1);radius=float(np.atleast_1d(d)[-1]);local=np.asarray(tree.query_ball_point(query,_expanded_radius(radius,3),workers=1),np.int64)
                        candidate=pos[local];legal=(ri[candidate]!=qi[row])&(rf[candidate]!=qf[row]);candidate,local=candidate[legal],local[legal]
                        delta=tree.data[local]-query;squared=delta[:,0]*delta[:,0]
                        for j in (1,2):squared+=delta[:,j]*delta[:,j]
                        order=np.lexsort((ri[candidate],squared))
                        if len(order)<count:raise AssertionError('Index omitted eligible budget rows')
                        cutoff=squared[order[count-1]];boundaries[row,col]=int((squared<=cutoff).sum());choose=order[:count]
                        ids=np.array(ri[candidate[choose]],copy=True);coordinates=np.array(tree.data[local[choose]],dtype=np.float32,copy=True)
                        returned[row,col]=len(ids)
                        if col==0:top[row,:count]=ids
                    times[row,col]=time.monotonic()-begin
            expected=unbundle(profiles[name]['profile'])
            if not np.array_equal(top,expected['map_top15_reference_ids']) or not np.array_equal(payload,expected['eligible_reference_count']):raise AssertionError('Original profile top15/payload mismatch: '+name)
            folder=out/'retained'/name;folder.mkdir();write(folder/'measurements.json',bundle(folder/'measurements.npz',dict(seconds=times,returned_rows=returned,boundary_rows=boundaries,payload_rows=payload)))
            indexes[name]=dict(serialized_index=record,build_seconds=build,serialization_seconds=serialized_seconds,reload_seconds=reload,named_views=len(indices),entries=sum(len(pos) for pos,_ in indices.values()),retired=True)
            records[name]=dict(definition=definition,index_bundle=name,measurements=bind(folder/'measurements.json'),budgets=budgets,search_seconds_total=times.sum(0).tolist(),search_seconds_quantiles={str(p):np.quantile(times,p,axis=0,method='higher').tolist() for p in (.5,.9,.95,.99,1)},mean_returned_rows=returned.mean(0).tolist(),payload_mean=float(payload.mean()),exact_all4096_top15_and_payload_profile_parity=True,detail_ID_coordinate_bytes_per_row=20,optional_overview_coordinate_bytes_per_row=12)
            p.unlink();del indices,rm,qm,expected;gc.collect();write(out/'progress.json',dict(completed=list(records),elapsed_seconds=time.monotonic()-start))
        if len(records)!=16 or len(indexes)!=15:raise AssertionError('Complete original final displayed index roster required')
        write(out/'result.json',dict(status='complete',result=dict(cases=records,index_bundles=indexes,scientific=spec['scientific'],profile=bind(spec['profile_result']),scope='All16 logical/15 unique final3D display products, full clean1M and4096dev, six original budgets. Native hidden metrics are diagnostic and are not display-index costs. Build/serialize/reload/search and ID/FP32 coordinate gather included; canonical placement, preprocessing, network/browser excluded. OS cache uncontrolled, no disk-cold claim. Serialized repeatable indexes retired after profile parity; hashes/sizes/rebuild source and all saved coordinates retained. Fractional tied-neighbor quality remains in original profiles, separate from deterministic ID payload prefixes.'),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
