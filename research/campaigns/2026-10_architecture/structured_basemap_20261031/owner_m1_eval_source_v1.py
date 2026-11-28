"""Original M1 evaluation roles with authenticated canonical-cache reuse."""
from pathlib import Path
import sys,time,traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_r4_assets_v1 import save_array


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);started=time.monotonic();guard=threadpool_limits(1);source=None
    try:
        science=read(checked(spec['scientific']));identity=science['source']['identity'];original=read(checked(identity['roles']));cache=read(checked(spec['reuse_cache']))['result'];roles={}
        def array(b):return np.load(checked(b),allow_pickle=False)
        for name,count in [('train_A_1000000',1000000),('reference_clean',1000000),('fitted_A',512)]:
            old=cache['roles'][name];record=original['records'][name];ids=array(old['ids']);families=array(old['families']);expected=np.load(checked(record['ids']),mmap_mode='r',allow_pickle=False)
            if not np.array_equal(ids,expected[:count]) or len(ids)!=count:raise ValueError('Original role order differs: '+name)
            expected._mmap.close();checked(cache['canonical'][name])
            if old['parent']!=record:raise ValueError('Original role prescription differs: '+name)
            roles[name]=dict(ids=old['ids'],families=old['families'],canonical_parent=cache['canonical'][name],rows=count,source_role=record,reused_from=spec['reuse_cache'])
        if roles['train_A_1000000']['canonical_parent']['canonical_bytes_sha256']!=science['source']['canonical_training_bytes_sha256']:raise ValueError('Canonical training digest differs')
        from .sources import Source
        from .p1_pipeline_v1 import clamp_known_import_effects
        source=Source('monet');import_guard,_=clamp_known_import_effects()
        if bind(source.role_path)!=identity['roles']:raise ValueError('Guarded role manifest differs')
        role=source.role('dev',4096);values=np.array(role[np.arange(4096)],np.float32,copy=True);ids=np.array(role.ids,np.int64,copy=True);families=array(original['records']['dev']['query_families']).astype(np.int64)
        old=cache['roles']['dev']
        if not(np.array_equal(ids[:2048],array(old['ids'])) and np.array_equal(families[:2048],array(old['families'])) and np.array_equal(values[:2048].view(np.uint32),array(cache['canonical']['dev']).view(np.uint32))):raise ValueError('Existing canonical dev prefix differs')
        roles['dev']=dict(ids=save_array(out/'retained/dev-ids.npy',ids),families=save_array(out/'retained/dev-families.npy',families),canonical_parent=save_array(out/'retained/dev-canonical.npy',values),rows=4096,source_role=original['records']['dev'])
        roles['unseen_fitted']=dict(ids=save_array(out/'retained/unseen-ids.npy',ids[:512]),families=save_array(out/'retained/unseen-families.npy',families[:512]),canonical_parent=roles['dev']['canonical_parent'],prefix_rows=512,rows=512,source_role='Authenticated first512 original dev')
        train_ids=array(roles['train_A_1000000']['ids']);fit_ids=array(roles['fitted_A']['ids']);fit_families=array(roles['fitted_A']['families'])
        if not np.isin(fit_ids,train_ids).all() or len(np.unique(fit_families))!=512:raise ValueError('Fitted panel membership or family count differs')
        if np.intersect1d(families,array(roles['train_A_1000000']['families'])).size or np.intersect1d(families,array(roles['reference_clean']['families'])).size:raise ValueError('Primary query families overlap a reference')
        write(out/'result.json',dict(status='complete',result=dict(roles=roles,scientific=spec['scientific'],reuse_cache=spec['reuse_cache'],verified_new_source_rows=source.verified_rows,source_read_seconds=source.read_seconds,source_pca_seconds=source.pca_seconds,scope='Original full4096dev,512fitted,training1M andclean1M; exact historical canonical FP32 bytes and original order. No candidate quality or protected roles.'),elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise
    finally:
        if source is not None:source.close()


if __name__=='__main__':main(sys.argv[1])
