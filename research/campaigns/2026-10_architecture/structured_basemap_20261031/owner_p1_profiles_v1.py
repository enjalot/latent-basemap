"""Full registered P1 R1 development profiles from saved point maps and truth."""
from pathlib import Path
import gc
import hashlib
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits,threadpool_info
from .durable_common import bind,checked,read,write
from .owner_r4_truth_v1 import CanonicalRows,bundle
from . import architecture_profiles_v1 as profiles,architecture_tail_profiles_v1 as tails
from .p1_root_regions_v1 import load_registered_tree


def unbundle(binding):
    record=read(checked(binding));result=dict(record['metadata'])
    with np.load(checked(record['array_archive']),allow_pickle=False) as arrays:
        for key,definition in record['arrays'].items():
            value=arrays[key]
            if list(value.shape)!=definition['shape'] or str(value.dtype)!=definition['dtype'] or hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()!=definition['sha256']:
                raise ValueError('Saved array content differs: '+key)
            result[key]=value
    return result


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic();guard=threadpool_limits(1);qsource=rsource=None
    try:
        if any(v['num_threads']!=1 for v in threadpool_info()):raise RuntimeError('Single-thread CPU required')
        scoring=read(checked(spec['scoring']));cached=read(spec['source_cache_result'])['result'];routing=read(spec['projection_result'])['result'];coordinates=routing['coordinates']
        panel=next(p for p in scoring['panels'] if p['id']==spec['panel']);qn=panel['queries'];rn=panel['references']
        qrole,rrole={'clean':('dev','reference_clean'),'fitted':('fitted_A','train_A_1000000'),'unseen_fitted':('dev','train_A_1000000')}[spec['panel']]
        truth_binding=read(spec['truth_result'])['result']['truth'];truth=unbundle(truth_binding)
        qi=np.load(checked(cached['roles'][qrole]['ids']),allow_pickle=False)[:qn];ri=np.load(checked(cached['roles'][rrole]['ids']),allow_pickle=False)[:rn]
        qf=np.load(checked(cached['roles'][qrole]['families']),allow_pickle=False)[:qn];rf=np.load(checked(cached['roles'][rrole]['families']),allow_pickle=False)[:rn]
        qsource=CanonicalRows(cached['canonical'][qrole],qn);rsource=CanonicalRows(cached['canonical'][rrole],rn)
        tree=load_registered_tree({k:scoring['region_tree'][k] for k in ('path','sha256')},scoring)
        fixed_root=np.load(checked(cached['coordinates'][qrole]['root2']),mmap_mode='r',allow_pickle=False)
        regions=tree.route(np.asarray(fixed_root[:qn]));fixed_root._mmap.close()
        records={};unresolved={};costs={}
        for definition in scoring['maps']:
            name=definition['id'];membership=definition['membership'];profile_id=name+'--'+spec['panel']
            if membership is not None and not routing['validity'][membership]['hard_route_qualified']:
                unresolved[profile_id]=dict(status='unresolved',reason='This saved router state does not satisfy the frozen full-support validity gate.',qualification=routing['validity'][membership]);continue
            key='root2' if definition['coordinate']=='retained-small-A4M-root2' else definition['coordinate']
            if key not in routing['parity']:
                unresolved[profile_id]=dict(status='unresolved',reason='This local branch has no complete qualified export.',detail=routing['unresolved']);continue
            if not routing['parity'][key]['passed']:raise ValueError('Point map parity missing '+key)
            qm=np.load(checked(coordinates[qrole][key]),mmap_mode='r',allow_pickle=False)
            rm=np.load(checked(coordinates[rrole][key]),mmap_mode='r',allow_pickle=False)
            qc=rc=None
            if membership is not None:
                qc=np.load(checked(routing['memberships'][membership][qrole]),allow_pickle=False)[:qn]
                rc=np.load(checked(routing['memberships'][membership][rrole]),allow_pickle=False)[:rn]
            t=time.monotonic()
            rank=profiles.point_window_rank(qm[:qn],rm[:rn],qi,ri,truth,query_families=qf,reference_families=rf,query_charts=qc,reference_charts=rc)
            rank_seconds=time.monotonic()-t;t=time.monotonic()
            profile,summary=tails.complete_current_profile(qsource,rsource,qi,ri,truth,rank,query_families=qf,reference_families=rf,root_regions=regions,query_charts=qc,reference_charts=rc,budget_rounding_rule=scoring['budget_rounding_rule'])
            tail_seconds=time.monotonic()-t;directory=out/'retained'/profile_id;directory.mkdir()
            record=bundle(directory/'profile.npz',profile);write(directory/'profile.json',record);write(directory/'summary.json',summary)
            records[profile_id]=dict(profile=bind(directory/'profile.json'),summary=bind(directory/'summary.json'),map=definition,
                query_map=coordinates[qrole][key],reference_map=coordinates[rrole][key],source_truth=truth_binding,
                memberships=None if membership is None else routing['memberships'][membership],
                movement='Exactly the fixed2D root coordinates; filtering changes candidate eligibility only.' if key=='root2' else 'Fixed local2D map; movement across different chart frames is N/A. H4 uses the identical coordinate array under every filter.')
            costs[profile_id]=dict(rank_seconds=rank_seconds,tail_source_excess_seconds=tail_seconds)
            write(out/'progress.json',dict(completed_profiles=list(records),unresolved_profiles=unresolved,elapsed_seconds=time.monotonic()-begun))
            qm._mmap.close();rm._mmap.close();del rank,profile,summary,qc,rc;gc.collect()
        write(out/'result.json',dict(status='complete',result=dict(profiles=records,unresolved=unresolved,costs=costs,panel=spec['panel'],scoring=spec['scoring'],elapsed_seconds=time.monotonic()-begun,
            scientific_comparison_complete=False,next='Shared paired-family uncertainty and complete-reference collision/cost assessment; registered multiplicity stays fixed.')))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-begun));raise
    finally:
        for reader in (qsource,rsource):
            if reader is not None:reader.close()

if __name__=='__main__':main(sys.argv[1])
