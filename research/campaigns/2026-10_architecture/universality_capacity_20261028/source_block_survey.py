"""Source-only composition of all already reserved disjoint training blocks."""
from .common import *
from .jobs import spec, enqueue
from . import sources, roles, source_cohorts, profiles
import numpy as np
import csv
import sys
import time

REG=ROOT/'registrations/U1-reserved-source-block-survey-v1.json'


def register():
    files=[__file__,sources.__file__,roles.__file__,source_cohorts.__file__,profiles.__file__]
    forecasts={}
    for ds in ['openalex','monet']:
        r=read(ROOT/'data'/ds/'source-regions-v1/complete.json')
        total=read(ROOT/'data'/ds/'roles.json')['all_training_rows']
        forecasts[ds]=dict(existing4M_region_stage_seconds=r['elapsed_seconds'],reserved_rows=total,
            additional_source_rows=total-4000000,linear_existing_stage_seconds=r['elapsed_seconds']*(total-4000000)/4000000,
            wall_bound_seconds=1200 if ds=='openalex' else 4200,threads=4,memory_gib=6,disk_gib=.02)
    immutable(REG,dict(status='registered',experiment_id='UC-U1-reserved-source-block-survey-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in files],
        roles={ds:bind(ROOT/'data'/ds/'roles.json') for ds in forecasts},
        regions={ds:bind(ROOT/'data'/ds/'source-regions-v1/complete.json') for ds in forecasts},
        question='How much do the already reserved, mutually disjoint training blocks differ in coarse source composition and centroid-distance distributions before fitting maps to them?',
        population='All reserved training streams: OpenAlexA/B/C4M; MONETA8M,B/C4M,D-J1M. This is the12M/23M prospective training union, not a survey of the entire18.3M/92.8M eligible inventory. Protected and confirmation/query families remain excluded. No map outputs or new fitted model are used.',
        partition='Within each frozen family-contiguous stream, use the nearest integer number of million-row blocks (half rounds up). Choose the nearest complete-family boundary at each interior nominal million-row mark, ties toward the shorter prefix, and retain the stream end. This avoids a tiny terminal block from nearest-family count deviations. Publish actual block rows/families and every boundary before reading new source vectors. No family may cross blocks.',
        probes='512 uniform-without-replacement row probes per block, RNG271029 forOpenAlex and371029 forMONET, advanced in alphabetical stream/block order. Freeze IDs/families/selectors before source reads; these remain source-only probes, not new map evaluation or confirmation roles.',
        region_measurement='Reuse the64 calibration-only centers and exact A4M assignments. Reconstruct the pinned KMeans predictor and require exact assignment parity on all16384 calibration rows before surveying other training vectors. Exhaustively assign every remaining reserved row. Report exact record-weighted and equal-family-weighted64-region proportions, row/family totals, and full block centroid-distance means/quantiles. Equal-family weighting averages member contributions within each atomic family.',
        comparisons='Report every block and its total-variation distance fromA-block1 for both composition estimands, plus exact MONET source-shard composition. Fixed source probes retain empirical distances/labels and a2000-family-bootstrap interval for their mean distance. Full-block counts/distributions are exact conditional on fixed centroids and finite reserved frames; no draw/fit robustness or semantic-coverage claim.',
        hypotheses='Large block-composition differences would motivate targeted coverage checks; small differences support only coarse source-mixture comparability. They cannot establish interchangeable learned maps or coverage of rare semantic groups.',
        forecast=forecasts,stopping='A failed parity, identity, family-boundary or resource check stops this diagnostic only. No automatic unusual-block fits, model replication, new dataset or confirmation opening.'))
    for ds,v in forecasts.items():
        enqueue(spec('19-source-block-survey-'+ds,MODULE+'.source_block_survey',['run',ds],
            threads=4,memory=6,seconds=v['wall_bound_seconds'],disk=.02,
            outputs=[ROOT/'reports'/f'source-block-survey-{ds}-v1.json'],card='U1',
            experiment='UC-U1-reserved-source-block-survey-v1',registration=REG,sources=files,category='diagnostic'),
            [dict(path=str(ROOT/'data'/ds/'source-regions-v1/complete.json'),status='complete')])


def boundaries(families,nominal=1000000):
    families=np.asarray(families)
    ends=np.r_[np.flatnonzero(families[1:]!=families[:-1])+1,len(families)].astype(np.int64)
    assert len(np.unique(families))==len(ends),'Family is not contiguous in frozen stream'
    count=max(1,(len(families)+nominal//2)//nominal)
    cuts=[0]+[roles.nearest_boundary(ends,j*nominal)[1] for j in range(1,count)]+[len(families)]
    assert np.all(np.diff(cuts)>0)
    assert all(families[x-1]!=families[x] for x in cuts[1:-1])
    return cuts


def qualify_boundaries():
    f=np.repeat(np.arange(4),[1,3,2,4])
    assert boundaries(f,3)==[0,4,6,10]
    assert roles.nearest_boundary(np.array([2,4]),3)==(1,2)
    return dict(atomic_partition=True,nearest_boundary_shorter_tie=True)


def run(ds):
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    import sklearn
    start=time.monotonic();registration=read(REG)
    for b in registration['sources']:checked(b)
    qualification=qualify_boundaries();source=sources.Source(ds)
    assert bind(source.role_path)==registration['roles'][ds]
    cr=read(checked(registration['regions'][ds]));region_data=np.load(checked(cr['artifacts']))
    parent=read(checked(cr['registration']));assert sklearn.__version__==parent['sklearn_version']
    closure=read(checked(source.roles['closure']));components=np.load(checked(closure['components']),mmap_mode='r')
    rng=np.random.default_rng(271029 if ds=='openalex' else 371029)
    out=ROOT/'data'/ds/'source-block-survey-v1';out.mkdir(exist_ok=True)
    blocks=[];stream_cache={};probe_ids=[];probe_families=[];probe_positions=[];probe_blocks=[]
    for name in sorted(k for k in source.roles['records'] if k.startswith('stream_')):
        role=source.role(name);family=np.asarray(components[role.rows]);cuts=boundaries(family)
        stream_cache[name]=(role,family)
        for j,(lo,hi) in enumerate(zip(cuts[:-1],cuts[1:])):
            assert hi-lo>=512
            probe=np.sort(rng.choice(hi-lo,512,replace=False)+lo);index=len(blocks)
            blocks.append(dict(id=name.removeprefix('stream_')+f'-block{j+1}',stream=name,
                start=lo,stop=hi,rows=hi-lo,families=int(len(np.unique(family[lo:hi]))),probe_positions=probe.tolist(),
                stream_role=source.roles['records'][name]))
            probe_positions.append(probe);probe_ids.append(role.ids[probe]);probe_families.append(family[probe]);probe_blocks.append(np.full(512,index,np.int16))
    frozen=out/'frozen-blocks-and-probes.json'
    frozen_record=dict(status='complete',created_utc=now(),registration=bind(REG),dataset=ds,
        blocks=blocks,probe_ids=[x.tolist() for x in probe_ids],probe_families=[x.tolist() for x in probe_families],
        new_block_region_or_distance_outcomes_obtained=False,scope=registration['population'])
    if frozen.exists():
        retained=read(frozen)
        for key in ['registration','dataset','blocks','probe_ids','probe_families']:
            assert frozen_record[key]==retained[key]
    else:immutable(frozen,frozen_record)
    predictor=KMeans(n_clusters=64,n_init=1,random_state=271028)
    predictor.cluster_centers_=region_data['centers'];predictor.n_features_in_=768;predictor._n_threads=4
    results=[];probed_labels=[];probed_distance=[];new_rows=0
    with threadpool_limits(limits=4):
        calibration=source.role('calibration').materialize()
        predicted=predictor.predict(calibration)
        assert np.array_equal(predicted,region_data['calibration_labels']),'Centroid assignment parity failed'
        del calibration
        qualification['all16384_calibration_labels_exact']=True
        for item in blocks:
            block_path=out/'blocks'/(item['id']+'.json')
            if block_path.exists():
                retained=read(block_path)
                assert retained['frozen_blocks']==bind(frozen) and retained['registration']==bind(REG)
                results.append(retained['result']);probed_labels.append(np.asarray(retained['probe_labels'],np.uint8))
                probed_distance.append(np.asarray(retained['probe_distances'],np.float32))
                continue
            role,family=stream_cache[item['stream']];lo=item['start'];hi=item['stop'];n=hi-lo
            reuse=item['stream']=='stream_A' and hi<=len(region_data['training_labels'])
            if reuse:
                labels=region_data['training_labels'][lo:hi];sq=region_data['training_squared_distance'][lo:hi]
            else:
                assert not(item['stream']=='stream_A' and lo<len(region_data['training_labels'])<hi),'Block crosses reusable A4M prefix'
                labels=np.empty(n,np.uint8);sq=np.empty(n,np.float32);order=np.argsort(role.rows[lo:hi],kind='stable')+lo
                for begin in range(0,n,20000):
                    take=order[begin:begin+20000];x=role[take];lab=predictor.predict(x)
                    labels[take-lo]=lab;sq[take-lo]=np.sum((x-predictor.cluster_centers_[lab])**2,axis=1)
                new_rows+=n
            local_family=family[lo:hi];ends=np.r_[np.flatnonzero(local_family[1:]!=local_family[:-1])+1,n]
            sizes=np.diff(np.r_[0,ends]);assert len(sizes)==item['families']
            weights=1/np.repeat(sizes,sizes);counts=np.bincount(labels,minlength=64)
            family_proportions=np.bincount(labels,weights=weights,minlength=64)/len(sizes)
            assert np.isclose(family_proportions.sum(),1,atol=1e-12) and counts.sum()==n
            distance=np.sqrt(sq);probe=np.asarray(item['probe_positions'])-lo
            pd=distance[probe];probed_labels.append(labels[probe]);probed_distance.append(pd)
            ci=profiles.mean_intervals(pd[:,None],local_family[probe])
            result=dict(id=item['id'],stream=item['stream'],rows=n,families=item['families'],
                row_region_counts=counts.tolist(),row_region_proportions=(counts/n).tolist(),
                equal_family_region_proportions=family_proportions.tolist(),
                source_centroid_distance_mean=float(distance.mean(dtype=np.float64)),
                source_centroid_distance_quantile_levels=[0,.1,.5,.9,.99,1],source_centroid_distance_quantiles=np.quantile(distance,[0,.1,.5,.9,.99,1]).tolist(),
                source_shard_pool20m_fraction=float(np.mean(role.rows[lo:hi]<19344847)) if ds=='monet' else None,
                fixed_source_probe_mean_distance=float(pd.mean(dtype=np.float64)),fixed_source_probe_mean_interval=ci,
                reused_A4M_assignments=reuse)
            results.append(result)
            immutable(block_path,dict(status='complete_block',registration=bind(REG),frozen_blocks=bind(frozen),
                result=result,probe_labels=labels[probe].tolist(),probe_distances=pd.tolist(),completed_utc=now()))
            write(out/'live.json',dict(status='running',completed_blocks=len(results),total_blocks=len(blocks),updated_utc=now()))
    base=results[0];assert base['id']=='A-block1'
    for row in results:
        for name in ['row_region_proportions','equal_family_region_proportions']:
            row[name+'_TV_from_A1']=float(.5*np.abs(np.asarray(row[name])-base[name]).sum())
    arrays=out/'fixed-source-probes.npz'
    np.savez_compressed(arrays,query_ids=np.concatenate(probe_ids),families=np.concatenate(probe_families),
        stream_positions=np.concatenate(probe_positions),block=np.concatenate(probe_blocks),
        labels=np.concatenate(probed_labels),centroid_distance=np.concatenate(probed_distance))
    csvp=DOCS/f'source-block-survey-{ds}.csv';portable=[]
    for row in results:
        for k in range(64):portable.append(dict(dataset=ds,block=row['id'],rows=row['rows'],families=row['families'],region=k,
            region_rows=row['row_region_counts'][k],row_fraction=row['row_region_proportions'][k],equal_family_fraction=row['equal_family_region_proportions'][k],
            row_composition_TV_from_A1=row['row_region_proportions_TV_from_A1'],equal_family_composition_TV_from_A1=row['equal_family_region_proportions_TV_from_A1']))
    with csvp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(portable[0]));writer.writeheader();writer.writerows(portable)
    immutable(ROOT/'reports'/f'source-block-survey-{ds}-v1.json',dict(status='complete',registration=bind(REG),dataset=ds,
        frozen_blocks=bind(frozen),regions=registration['regions'][ds],roles=registration['roles'][ds],
        rows=sum(v['rows'] for v in results),families=sum(v['families'] for v in results),blocks=results,
        newly_assigned_rows=sum(v['rows'] for v in results if not v['reused_A4M_assignments']),
        rows_assigned_in_this_attempt=new_rows,reused_A4M_rows=sum(v['rows'] for v in results if v['reused_A4M_assignments']),
        block_checkpoints=[bind(out/'blocks'/(v['id']+'.json')) for v in results],
        qualification=qualification,fixed_source_probes=bind(arrays),portable_table=bind(csvp),
        validity='Atomic family blocks within the already frozen disjoint training streams; pinned calibration-only predictor parity; all rows assigned or reused from its bound A4M record.',
        uncertainty='Full-block composition and distance distributions are exact for these finite blocks and fixed centroids. Source-probe intervals resample their families only. No uncertainty across centroid fits, learned maps or the unobserved broader population is estimated.',
        mechanism='Coarse source-mixture comparability or discrepancy; cannot establish map interchangeability or semantic rare-region adequacy.',
        utility='Descriptive basis for later coverage investigations, with no automatic block selection or new fits.',promotion='Not assessed.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
