"""Complete original M1 angular panels at saved initial/half/final states."""
from pathlib import Path
import sys,time,traceback
from .durable_common import bind,checked,read,write


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);start=time.monotonic();canonical=None
    try:
        from .owner_p4_worker_v1 import environment
        np,torch,guard=environment(spec)
        from . import m1_components_v1 as components,m1_geometry_batched_v1 as g
        from .owner_m1_cohorts_v1 import array
        from .owner_p1_profiles_v1 import unbundle
        from .owner_r4_truth_v1 import bundle
        from .owner_m1_profiles_v1 import summary
        components.geometry=g
        source=read(spec['source_result'])['result'];fit=read(spec['root_result'])['result'];final=read(spec['geometry_result'])['result']
        panels={law:unbundle(v['arrays']) for law,v in final['pairs'].items()}
        check_positions=array(fit['exports']['0']['E16xH16']['positions'])[:64]
        positions=np.unique(np.concatenate([check_positions]+[p['pairs'].reshape(-1) for p in panels.values()]))
        canonical=np.load(checked(source['canonical_input']),mmap_mode='r',allow_pickle=False)
        records={};qualified={}
        for update in ('0','80776'):
            record=fit['exports'][update]['E16xH16'];model=components.CurvedRoot('E16xH16')
            model.load_state_dict(torch.load(checked(record['model']),map_location='cpu',weights_only=False)['model']);model.to('cuda:0').eval().requires_grad_(False)
            ee=np.empty((len(positions),16),np.float32);vv=np.empty((len(positions),16),np.float64);rr=np.empty((len(positions),32),np.float32)
            with torch.no_grad():
                for first in range(0,len(positions),4096):
                    n=min(4096,len(positions)-first);padded=np.zeros((4096,768),np.float32);padded[:n]=canonical[positions[first:first+n]]
                    with g.batch_checks():_,e,v,scalar,raw=model(torch.from_numpy(padded).to('cuda:0'),body_amp=False)
                    ee[first:first+n]=e[:n].float().cpu().numpy();vv[first:first+n]=v[:n].cpu().numpy();rr[first:first+n]=raw[:n].cpu().numpy()
            observed=np.searchsorted(positions,check_positions)
            for key,values in [('e',ee),('v',vv),('raw',rr)]:
                target=array(record[key])[:64]
                if values[observed].tobytes()!=target.tobytes():raise AssertionError('Saved canonical checkpoint projection differs: '+update+'/'+key)
            qualified[update]=dict(model=record['model'],exact_saved_calibration_rows=64,projected_union_rows=len(positions),scalar=float(scalar))
            del model;torch.cuda.empty_cache();records[update]={};c=torch.tensor(record['scalar'],dtype=torch.float64)
            for law,panel in panels.items():
                a,b=np.searchsorted(positions,panel['pairs']).T;left=vv[a];right=vv[b];de=ee[a].astype(np.float64)-ee[b].astype(np.float64);native=np.empty(len(a),np.float64)
                for first in range(0,len(a),8192):
                    with torch.no_grad(),g.batch_checks():d,_=g.stable_geometry(torch.from_numpy(left[first:first+8192]),torch.from_numpy(right[first:first+8192]),c)
                    native[first:first+len(d)]=d.numpy()
                norms=np.sqrt(np.sum(left*left,axis=1)*np.sum(right*right,axis=1));cosine=np.full(len(a),np.nan)
                np.divide(np.sum(left*right,axis=1),norms,out=cosine,where=norms!=0);angles=np.arccos(np.clip(cosine,-1,1));e2=np.sum(de*de,axis=1)
                folder=out/'retained'/update/law;folder.mkdir(parents=True);write(folder/'arrays.json',bundle(folder/'arrays.npz',dict(angles=angles,H_factor_squared=native,E_factor_squared=e2,native_product_squared=native+e2)))
                records[update][law]=dict(arrays=bind(folder/'arrays.json'),original_pair_binding=final['pairs'][law]['arrays'],angular=summary(angles),H_factor=summary(native),E_factor=summary(e2),numerical_cosine_outside_unit=int((np.abs(cosine)>1).sum()),zero_radius_pairs=int((norms==0).sum()),scalar=record['scalar'])
        records['161551']=final['pairs']
        write(out/'result.json',dict(status='complete',result=dict(checkpoints=records,projection_checks=qualified,scientific=spec['scientific'],root_result=bind(spec['root_result']),final_geometry=bind(spec['geometry_result']),
            scope='Exactly original fixed32768 uniform and32768 weighted-positive full-training pair identities at initialization,80776 and161551 accepted updates. Missing endpoints reconstructed from immutable saved H states using actual fixed4096 canonical FP32 body/FP64 cap.64 saved calibration rows per state checked byte-exact. Final arrays reused. These saved-state pair diagnostics are not a reconstruction of every AMP training forward; all original accepted-gradient and cap-observer records remain separately authoritative. No fitting, new population, pair law or changed gate.'),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise
    finally:
        if canonical is not None:canonical._mmap.close()


if __name__=='__main__':main(sys.argv[1])
