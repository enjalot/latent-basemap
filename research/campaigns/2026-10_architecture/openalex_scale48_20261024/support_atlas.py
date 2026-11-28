"""Training-only source ownership at actual2M/4M; corrected parent models only."""
from .common import *
from .public_source import Source
from experiments.openalex_windows_20261024.atlas_partition import graph,metis,floorplan,VENDOR
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
from experiments.openalex_windows_20261024.scale_atlas import vote_owner
from experiments.openalex_windows_20261024.train import pack
import numpy as np
import sys
import time


def preflight():
    source=Source('openalex-denseon');parents={};graphs={}
    for m in [2000000,4000000]:
        p=RANK/'correction'/f'oa-{m}-N2-common-v3/fit_receipt.json';fit=read(p)
        review=RANK/'reports'/f'oa-{m}-N2-common-v3-review.json';r=read(review)
        assert r['status']=='passed' and not r['failures'] and r['fit_receipt']==bind(p)
        roles={};train=f'train_{m//1000000}m'
        for role,alias in [(train,'train'),('dev_queries','dev_queries'),('ref_heldout','ref_heldout'),('proj_8m','projection')]:
            if m==2000000 and role=='proj_8m':
                ep=PRIOR/'fits/openalex-denseon-2000000-N2-s42-parent/fit_receipt.json';extended=read(ep)
                assert extended['status']=='complete' and extended['parent_training_reused'] and extended['new_fit_seconds']==0
                assert extended['model_sha256']==fit['model_sha256'] and sha(extended['model_path'])==fit['model_sha256']
                rec=extended['inference_roles']['proj_8m'];a=rec['coordinates'];assert bind(a['path'])==a
                assert np.load(a['path'],mmap_mode='r').shape==(8000000,2)
                assert bind(rec['stable_ids_prefix_of']['path'])==rec['stable_ids_prefix_of']
                np.testing.assert_array_equal(source.arrays(role)[1],np.load(rec['stable_ids_prefix_of']['path']))
                roles[role]=a
                continue
            rec=fit['inference_roles'][alias];a=rec['coordinates'];assert bind(a['path'])['sha256']==a['sha256']
            ids=source.arrays(role)[1];np.testing.assert_array_equal(ids,np.load(rec['ids_path'],mmap_mode='r'))
            assert sha(rec['ids_path'])==rec['ids_sha256']
            assert np.load(a['path'],mmap_mode='r').shape==(len(ids),2)
            roles[role]=dict(path=a['path'],sha256=a['sha256'])
        parents[str(m)]=dict(receipt=bind(p),review=bind(review),roles=roles,
            updates=fit['realized_positive_lr_updates'],binding=fit['binding'])
        root=(Path(fit['binding']['edges_path']).parent.parent if m==2000000 else
            BENCH/'matrix-templates-v9/openalex-denseon-rowwise-v2/4m')
        # Both corrected support scales retain the reviewed graph/gather named
        # in their actual fit bindings, rather than an obsolete recipe template.
        binding=fit['binding']
        spec_path=Path(r['spec']['path']) if 'spec' in r else None
        if spec_path and spec_path.exists():
            spec=read(spec_path)
            if spec.get('graph_receipt_path'):root=Path(spec['graph_receipt_path']).parent.parent
        gp=root/'graph/graph_receipt.json';gather=root/'materialized/gather_receipt.json'
        assert read(gp)['status']=='complete' and read(gather)['status']=='complete'
        fuzzy=Path(fit['binding']['edges_path']).with_name('fuzzy_receipt.json')
        assert sha(fuzzy)==fit['binding']['edges_receipt_sha256']
        assert sha(gp)==read(fuzzy)['graph_receipt_sha256']
        assert sha(gp.parent/'knn_indices.npy')==read(fuzzy)['knn_indices_sha256']
        knn=np.load(gp.parent/'knn_indices.npy',mmap_mode='r');assert knn.shape==(m,15)
        assert knn.min()>=0 and knn.max()<m
        graphs[str(m)]=dict(receipt=bind(gp),indices=bind(gp.parent/'knn_indices.npy'),
            distances=bind(gp.parent/'knn_cosine_distances.npy'),gather_receipt=bind(gather))
    np.testing.assert_array_equal(source.arrays('train_2m')[1],source.arrays('train_4m')[1][:2000000])
    source.close();write(ROOT/'data/support-atlas/manifest.json',dict(status='passed',parents=parents,graphs=graphs,
        nested_training_ID_prefix_verified=True,source=bind(Path(__file__)),protected_roles_opened=False,completed_utc=now()))


def partition(m,parts):
    start=time.monotonic();m=int(m);parts=int(parts)
    regp=ROOT/'registrations/support-atlas-scale-v1.json';reg=read(regp)
    assert [m,parts] in reg['conditions']
    qualp=ROOT/'reports/support-atlas-qualification-v1.json';q=read(qualp);assert q['status']=='passed'
    assert q['source']==bind(REPO/'experiments/openalex_windows_20261024/atlas_partition.py')
    for rel,h in q['vendor'].items():assert sha(VENDOR/rel)==h
    manifest=read(ROOT/'data/support-atlas/manifest.json');parent=manifest['parents'][str(m)]
    train=f'train_{m//1000000}m';y=np.asarray(np.load(parent['roles'][train]['path']),np.float64)
    gb=manifest['graphs'][str(m)];assert bind(gb['indices']['path'])==gb['indices']
    knn=np.load(gb['indices']['path'],mmap_mode='r');a=graph(knn);owner,cut=metis(a,parts);del a
    lo,hi,geometry=floorplan(y,owner);counts=np.bincount(owner)
    name=f'support{m//1000000}m-N2-metis{parts}-s42';out=ROOT/'partitions'/name;out.mkdir(parents=True)
    for key,value in [('owner.i32.npy',owner),('lower.f64.npy',lo),('upper.f64.npy',hi)]:np.save(out/key,value)
    coverage=(owner[knn]==owner[:,None]).mean(axis=1)
    record=dict(status='complete',name=name,dataset='openalex-denseon',training_rows=m,dimension=2,method='metis',
        requested_leaves=parts,realized_leaves=parts,parent=parent['receipt'],owner=bind(out/'owner.i32.npy'),
        lower=bind(out/'lower.f64.npy'),upper=bind(out/'upper.f64.npy'),geometry=geometry,cut_weight=cut,
        training_source_graph=gb,training_graph_coverage=dict(mean=float(coverage.mean()),quantiles=np.quantile(coverage,[0,.05,.5,.95,1]).tolist()),
        training_point_weighted_owner_population=float(np.sum(counts.astype(np.float64)**2)/m),
        occupancy_quantiles=np.quantile(counts,[0,.05,.5,.95,1]).tolist(),selection_roles=[train],
        routing='Majority exact15 training-anchor owners with nearest-anchor group ties; no query/reference outcomes choose geometry.',
        new_coarse_atlas=True,qualification=bind(qualp),registration=bind(regp),source=bind(Path(__file__)),completed_utc=now())
    write(out/'partition.json',record)
    coarse,transforms=pack(y,record,owner);coarse=coarse.astype(np.float32)
    geo=Rectangles(record);route=geo.route(coarse)[0];np.testing.assert_array_equal(route[:,1],owner);assert not route[:,0].any()
    cp=out/'coarse';cp.mkdir();np.save(cp/(train+'.npy'),coarse)
    write(out/'coarse-training.json',dict(status='complete',partition=bind(out/'partition.json'),
        corrected_parent=parent['receipt'],coordinates=bind(cp/(train+'.npy')),transforms=transforms,
        source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def route(m,parts):
    m=int(m);parts=int(parts);name=f'support{m//1000000}m-N2-metis{parts}-s42'
    pf=ROOT/'partitions'/name/'partition.json';p=read(pf);ct=read(pf.parent/'coarse-training.json')
    manifest=read(ROOT/'data/support-atlas/manifest.json');parent=manifest['parents'][str(m)]
    owner=np.load(p['owner']['path']);lo=np.load(p['lower']['path']);hi=np.load(p['upper']['path']);geo=Rectangles(p)
    ts=ct['transforms'];scale=np.array([t['scale'] for t in ts]);lc=np.array([t['local_center'] for t in ts]);wc=np.array([t['world_center'] for t in ts])
    train=f'train_{m//1000000}m';roles={train:dict(coordinates=ct['coordinates'],rows=m)};audits={}
    for role in ['dev_queries','ref_heldout','proj_8m']:
        ap=(ROOT/'anchors-4m' if m==4000000 else PRIOR/'anchors-2m')/'openalex-denseon'/f'{role}.json'
        ar=read(ap);assert ar['status']=='complete' and ar['source_anchor_training_rows']==m
        ab=ar['neighbors'];assert bind(ab['path'])==ab;anchors=np.load(ab['path'],mmap_mode='r')
        base=np.load(parent['roles'][role]['path'],mmap_mode='r');assert len(base)==len(anchors)
        cp=pf.parent/'coarse';dest=cp/(role+'.npy');lp=cp/(role+'.owners.npy')
        values=np.lib.format.open_memmap(dest,mode='w+',dtype='<f4',shape=base.shape)
        labels=np.lib.format.open_memmap(lp,mode='w+',dtype='<i4',shape=(len(base),));retained=0
        for a in range(0,len(base),16384):
            sl=slice(a,min(a+16384,len(base)));ao=owner[anchors[sl]];label=vote_owner(ao)
            np.testing.assert_array_equal(vote_owner(ao[::-1]),label[::-1])
            mapped=wc[label]+(np.asarray(base[sl],np.float64)-lc[label])*scale[label,None]
            mapped=np.maximum(lo[label]+.01*(hi[label]-lo[label]),np.minimum(hi[label]-.01*(hi[label]-lo[label]),mapped)).astype(np.float32)
            routed=geo.route(mapped)[0];np.testing.assert_array_equal(routed[:,1],label);assert not routed[:,0].any()
            values[sl]=mapped;labels[sl]=label;retained+=int((ao==label[:,None]).sum())
        values.flush();labels.flush();roles[role]=dict(coordinates=bind(dest),owners=bind(lp),rows=len(base),anchors=ab)
        audits[role]=dict(retained_training_anchor_fraction=retained/(len(base)*15),independent_voting=True,route_replay_exact=True)
    write(pf.parent/'coarse-parent.json',dict(status='complete',partition=bind(pf),corrected_parent=parent['receipt'],roles=roles,
        transforms=ts,routing_audits=audits,training_only_owner_fit=True,independent_query_owner_votes=True,protected_roles_opened=False,
        source=bind(Path(__file__)),registration=p['registration'],completed_utc=now()))


if __name__=='__main__':
    {'preflight':preflight,'partition':partition,'route':route}[sys.argv[1]](*sys.argv[2:])
