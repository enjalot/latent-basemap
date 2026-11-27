"""Bounded profile completion for reference-scale codes, with no model changes."""
from .common import *
from .jobs import enqueue,spec
import numpy as np
import sys
import time

REG=ROOT/'registrations/code-reference-profile-v1.json'
OUT=ROOT/'reports/code-reference-profile-v1.json'


def register():
    from . import code_reference_scale,code_learning_screen
    from experiments.openalex_scale48_20261024 import public_source
    immutable(REG,dict(status='registered',experiment_id='BDS-P5-reference-profile-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),
        source=bind(__file__),result=bind(ROOT/'reports/code-reference-scale-v1.json'),original=bind(ROOT/'registrations/code-reference-scale-v1.json'),
        projection_source=bind(code_reference_scale.__file__),uncertainty=bind(code_learning_screen.__file__),reader=bind(public_source.__file__),
        question='Do exact reference-coordinate collisions join distinct stored source vectors, and what is the retrieval frontier on the fixed256-query overlap between reference populations?',
        collision='Find exact duplicate coordinate groups in every frozen endpoint, then compare original sourceFP16 bytes within each group. Report identical-source and distinct-source collapses separately. No eligibility changes.',
        overlap='Use previously fixed256 exposed query positions only. Compare existing16,384-reference and1M-reference recalls, maintaining each population’s own source truth and actual budgets. This is a descriptive population change, not independent confirmation or a common-truth causal contrast. Source FP32 reduction backends differ and remain linked.',
        other='Descriptive95% paired full4096-query learned96-minus-PCA96 profiles and tails; original precision/sharing gates unchanged.',
        stopping='One saved-artifact profile audit; no new fit, calibration or parameter search.',forecast=dict(cpu_wall_seconds=300,threads=2,host_gib=8,new_storage_gib=.01,gpu_stage_hours=0)))
    enqueue(spec('code-reference-profile-v1',MODULE+'.code_reference_profile',['run'],threads=2,memory=8,seconds=300,disk=.01,outputs=[OUT],
        card='P5',experiment='BDS-P5-reference-profile-v1',registration=REG,category='followup',sources=[__file__,code_reference_scale.__file__,code_learning_screen.__file__,public_source.__file__,Path(__file__).with_name('common.py')]))


def run():
    from .code_reference_scale import FOLDER,ENDPOINTS,KEYS
    from .code_learning_screen import interval
    from experiments.openalex_scale48_20261024.public_source import Source
    started=time.monotonic();r=read(REG);checked(r['source']);result=read(checked(r['result']));orig=read(checked(r['original']));a=read(checked(orig['audit']))
    roles=np.load(checked(a['roles']));oldroles=np.load(ROOT/'targets/code-prefix-precision-v1/roles.npz');qp=oldroles['query_positions'];source=Source('monet-dino-full')
    collisions={};overlap={};data={k:np.load(checked(read(checked(result['reports'][k]))['arrays'])) for k in KEYS}
    for key in KEYS:
        if key=='native2':z=np.load(checked(a['native_coordinates']['ref_heldout']))
        else:
            endpoint,precision=key.rsplit('-',1);p=read(FOLDER/('pca.json' if endpoint.startswith('pca') else 'learned.json'));entry=p['artifacts'][endpoint]
            z=np.load(checked(entry['int8'] if precision=='int8' else entry['reference'])).astype(np.float32)
            if precision=='int8':z*=np.load(checked(entry['scale']))
        unique,inverse,count=np.unique(z,axis=0,return_inverse=True,return_counts=True);del unique
        records=[];distinct_collapse=0;same_collapse=0
        for group in np.flatnonzero(count>1):
            positions=np.flatnonzero(inverse==group);raw=source.store.read_rows(source.arrays('ref_heldout')[0][positions],dtype=source.store.dtype);source.store.release()
            blobs=np.ascontiguousarray(raw).view(np.dtype((np.void,raw.dtype.itemsize*raw.shape[1]))).ravel();distinct=len(np.unique(blobs))
            distinct_collapse+=distinct-1;same_collapse+=len(positions)-distinct
            records.append(dict(reference_positions=positions.tolist(),source_ids=roles['reference_ids'][positions].tolist(),distinct_stored_vectors=distinct))
        collisions[key]=dict(reference_coordinate_collisions=int(np.sum(count-1)),distinct_source_collapses=distinct_collapse,identical_source_duplicates=same_collapse,groups=records)
        if key.startswith(('pca','native')):
            prior=read(ROOT/'reports/code-prefix-precision-v1.json');oldscore=np.load(checked(prior['scores'][key]['arrays']))
        else:
            endpoint,precision=key.rsplit('-',1);arm='nested' if endpoint=='nested96' else endpoint;prior=read(ROOT/'scores/code-learning-v1'/arm/'summary.json')
            oldscore=np.load(checked(prior['scores']['16384-code96-'+precision]['arrays']))
        overlap[key]=dict(small_reference_mean=oldscore['recall'].mean(0).tolist(),large_reference_same_query_mean=data[key]['recall'][qp].mean(0).tolist(),
            large_minus_small=interval(data[key]['recall'][qp]-oldscore['recall'],roles['query_components'][qp]),small_actual_budgets=oldscore['actual_budget'][0].tolist(),large_actual_budgets=data[key]['actual_budget'][0].tolist())
    source.close();contrasts={}
    for arm in ['independent96','nested96']:
        contrasts[arm+' minus pca96']=interval(data[arm+'-fp32']['recall']-data['pca96-fp32']['recall'],roles['query_components'])
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),collisions=collisions,fixed_query_reference_profiles=overlap,learned_vs_pca=contrasts,
        decisions=dict(validity='Frozen coordinates, exact stored source-byte comparison and original exposed query overlap.',mechanism='Source duplicates separated from representation collisions; changing reference population changes its truth task.',utility='Original precision frontiers retained; overlap is descriptive.',promotion='not_assessed'),
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]]()
