"""Exact original M3 coordinate/source collisions and query-reference matches."""
from pathlib import Path
import gc
import sys
import time
import traceback
from .durable_common import bind,checked,read,write
from .owner_m3_final_projection_v1 import completed


def run(spec,out,np):
    from scipy.spatial import cKDTree
    from .architecture_collisions_v1 import profile,POLICY
    from .owner_r4_truth_v1 import CanonicalRows,bundle
    data,source_binding=completed(**spec['evaluation_source'])
    def array(binding):return np.load(checked(binding),allow_pickle=False)
    identities={}
    for role,value in data['roles'].items():
        ids,families=array(value['ids']),array(value['families'])
        unique_ids,id_counts=np.unique(ids,return_counts=True)
        unique_families,family_counts=np.unique(families,return_counts=True)
        if len(unique_ids)!=len(ids) or len(ids)!=value['rows']:
            raise ValueError('Original complete role with unique stable IDs required')
        identities[role]=dict(rows=len(ids),distinct_ids=len(unique_ids),duplicate_ID_groups=int((id_counts>1).sum()),
            distinct_families=len(unique_families),duplicate_family_groups=int((family_counts>1).sum()),
            rows_in_repeated_families=int(family_counts[family_counts>1].sum()),largest_family=int(family_counts.max()),
            ids=value['ids'],families=value['families'])
    maps={}
    for producer in spec['projections']:
        placement,placement_binding=completed(**producer)
        for name,record in placement['records'].items():
            if record['dataset']==spec['dataset']:
                maps[record['arm']]=dict(record,projection_result=placement_binding)
    if set(maps)!={'O6','A2','M256','F0'}:
        raise ValueError('Original four-map roster required')
    results={}
    for arm,record in maps.items():
        if record['evaluation_source']!=source_binding:
            raise ValueError('Original canonical source population differs')
        folder=out/'retained'/arm;folder.mkdir()
        populations={}
        for role in data['roles']:
            ids=array(data['roles'][role]['ids'])
            coordinates=array(record['coordinates'][role])
            source=CanonicalRows(data['roles'][role]['canonical'])
            try:
                result=profile(coordinates,source,ids)
                raw=result.pop('raw_coordinates')
                path=folder/(role+'-collisions.json')
                write(path,bundle(path.with_suffix('.npz'),raw))
                populations[role]=dict(summary={k:v for k,v in raw.items() if not isinstance(v,np.ndarray)},
                    exact_groups=bind(path),coordinates=record['coordinates'][role],
                    canonical_source=data['roles'][role]['canonical'],identities=identities[role],
                    diagnostics=result)
            finally:source.close()
            del raw,result,coordinates,ids;gc.collect()
            write(out/'progress.json',dict(map=arm,populations=list(populations),completed=list(results)))
        matches={}
        for reference,panels in [('reference_clean',[('primary','dev',4096)]),
                                 ('train_A_1000000',[('fitted','fitted_A',512),('unseen','dev',512)])]:
            rm=array(record['coordinates'][reference]);ri=array(data['roles'][reference]['ids']);rf=array(data['roles'][reference]['families'])
            tree=cKDTree(rm.astype(np.float64),leafsize=16,copy_data=True,balanced_tree=True,compact_nodes=True)
            family_order=np.argsort(rf,kind='stable');ordered_family=rf[family_order]
            id_order=np.argsort(ri,kind='stable');ordered_id=ri[id_order]
            for panel,role,count in panels:
                qm=array(record['coordinates'][role])[:count];qi=array(data['roles'][role]['ids'])[:count];qf=array(data['roles'][role]['families'])[:count]
                # FP32 coordinates promoted toFP64 cannot acquire a false
                # zero squared distance through FP64 underflow.
                total=np.asarray(tree.query_ball_point(qm.astype(np.float64),0.,eps=0.,workers=1,return_length=True),np.int64)
                same_family=np.zeros(count,np.int64);same_ID=np.zeros(count,np.int64)
                left=np.searchsorted(ordered_family,qf,side='left');right=np.searchsorted(ordered_family,qf,side='right')
                self_positions=np.searchsorted(ordered_id,qi)
                for row in range(count):
                    positions=family_order[left[row]:right[row]]
                    same_family[row]=int(np.count_nonzero(np.all(rm[positions]==qm[row],axis=1)))
                    pos=self_positions[row]
                    if pos<len(ri) and ordered_id[pos]==qi[row]:
                        j=id_order[pos]
                        if rf[j]!=qf[row]:raise ValueError('Stable ID/family identity conflict')
                        same_ID[row]=int(np.array_equal(rm[j],qm[row]))
                eligible=total-same_family
                if np.any(eligible<0) or np.any(same_ID>same_family):
                    raise AssertionError('Exact coordinate collision exclusion counts disagree')
                path=folder/(panel+'-query-reference.json')
                write(path,bundle(path.with_suffix('.npz'),dict(query_ids=qi,query_families=qf,
                    all_reference_coordinate_matches=total,same_family_coordinate_matches=same_family,
                    same_ID_coordinate_matches=same_ID,eligible_coordinate_matches=eligible)))
                matches[panel]=dict(query_role=role,reference_role=reference,queries=count,references=len(ri),
                    measurements=bind(path),queries_with_any_raw_match=int(np.count_nonzero(total)),
                    queries_with_eligible_match=int(np.count_nonzero(eligible)),
                    total_raw_pairs=int(total.sum()),total_eligible_pairs=int(eligible.sum()),
                    largest_raw_group=int(total.max()),largest_eligible_group=int(eligible.max()),
                    scope='Exact query/reference coordinate equality, with ID and family exclusions separately counted. Distinct-source classes are audited in full reference populations above; coordinate equality alone is not called a distinct-input collision.')
            del tree,rm,ri,rf,family_order,ordered_family,id_order,ordered_id;gc.collect()
        results[arm]=dict(model=record['model'],projection=record['projection_result'],populations=populations,query_reference=matches)
        write(out/'progress.json',dict(completed=list(results),records=results))
    return dict(dataset=spec['dataset'],scientific=spec['scientific'],source=source_binding,records=results,
        policy=POLICY,scope='All four saved maps, both full1M references plus original calibration8192/dev4096/fitted512. Exact numeric FP32 coordinates with signed-zero equality; complete distinct canonical768 source groups verified by full vectors, ID/family multiplicity separate. All three original query/reference panels have exact zero-distance counts. No sampled large groups, near-collision or unseen-population injectivity claim; complete nonzero scientific boundary ties remain in original profile/index consumers.')


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);start=time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        np,torch,guard=environment(spec);result=run(spec,out,np)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
