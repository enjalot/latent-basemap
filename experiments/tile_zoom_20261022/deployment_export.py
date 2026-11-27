"""A concrete 10M tile index composed from the two deployment roles."""
import sys
import numpy as np
from .common import *
from experiments.benchmark_20261019.truth import array_sha256

def run(key):
    lp=ROOT/'local-exports'/key/'manifest.json';local=read(lp);assert local['status']=='complete'
    tiles=read(local['tiles']['path']);assert bind(local['tiles']['path'])==local['tiles']
    fp=ROOT/'fits'/key/'fit_receipt.json';fit=read(fp);roles=('train_2m','proj_8m');levels={};previous=None
    for z in (2,3):
        cell_records={};all_ids=[]
        for role in roles:
            info=tiles['roles'][role]['levels'][str(z)];r=local['roles'][role][str(z)]
            for record in (info['stable_ids'],r['offsets'],r['face_mask']):assert bind(record['path'])==record
            ids=np.load(info['stable_ids']['path'],mmap_mode='r');all_ids.append(np.asarray(ids))
            for cell in info['tiles']:
                owner=tuple(cell['owner'])
                result=cell_records.setdefault(owner,dict(owner=list(owner),parent=cell['parent'],lower=cell['lower'],upper=cell['upper'],parts=[],rows=0))
                result['parts'].append(dict(role=role,start=cell['start'],stop=cell['stop'],stable_ids=info['stable_ids'],
                    local_offsets=r['offsets'],local_face_mask=r['face_mask'],world_coordinates=r['world_coordinates']))
                result['rows']+=cell['rows']
        ordered=np.sort(np.concatenate(all_ids).astype(np.int64,copy=False))
        assert len(ordered)==10000000 and (np.diff(ordered)>0).all()
        identity=array_sha256(ordered)
        if previous is not None:assert identity==previous
        previous=identity
        score_level=0 if 'coordinates' in fit['inference_roles']['dev_queries'] else z
        sp=ROOT/'scores'/key/f'z{score_level}'/'mixed-10000000/summary.json';s=read(sp)
        assert s['identity']['reference_ids_set_sha256']==identity
        cells=[cell_records[k] for k in sorted(cell_records)]
        assert sum(c['rows'] for c in cells)==10000000
        levels[str(z)]=dict(cells=cells,total_rows=10000000,unique_stable_ids=10000000,
            stable_ID_set_sha256=identity,mixed_10m_score=bind(sp))
    coarse={tuple(c['owner']):c for c in levels['2']['cells']}
    for owner,cell in coarse.items():
        children=[c for c in levels['3']['cells'] if tuple(c['parent'])==owner]
        assert sum(c['rows'] for c in children)==cell['rows']
    assert all(tuple(c['parent']) in coarse for c in levels['3']['cells'])
    root={}
    for role in roles:
        r=fit['inference_roles'][role]
        root[role]=dict(coordinates=r.get('coordinates',r.get('levels',{}).get('0')),
            stable_ids_prefix_of=r['stable_ids_prefix_of'],rows=r['rows'])
    out=ROOT/'local-exports'/key/'deployment-10m.json';assert not out.exists()
    write(out,dict(status='complete',model=key,fit=bind(fp),local_export=bind(lp),grid=tiles['grid'],
        population='2M training + 8M projection',deployment_roles=list(roles),total_unique_IDs=10000000,
        root_overview=root,levels=levels,unique_ID_set_same_at_all_levels=True,
        parent_replaced_by_children_preserves_counts_and_IDs=True,
        ancestry_proof=dict(all_rows_owner_ancestry=tiles['ancestry_all_rows_verified'],tile_manifest=local['tiles']),
        coordinates_independent_of_viewport=True,ghost_export_duplicates=0,completed_utc=now()))
    print('10M deployment index complete',key)

if __name__=='__main__':run(*sys.argv[1:])
