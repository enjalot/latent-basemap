"""Complete M1 exact numeric collisions, with source-equivalence verification."""
from pathlib import Path
import sys,time,traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_m1_cohorts_v1 import array
from .owner_m4_truth_v1 import Rows
from .owner_r4_truth_v1 import bundle
from .architecture_collisions_v1 import _view,canonical,digest


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);start=time.monotonic();guard=threadpool_limits(1)
    try:
        source=read(spec['evaluation_source_result'])['result'];train=read(spec['training_projection_result'])['result'];evaluation=read(spec['evaluation_projection_result'])['result'];heads=read(spec['head_result'])['result'];records={};populations={};roles={'train':train,**evaluation['roles']}
        for role,data in roles.items():
            population=source['roles']['train_A_1000000' if role=='train' else role];ids=array(population['ids']);reader=Rows(population);charts=array(data['charts']);folder=out/'retained'/role;folder.mkdir()
            try:
                fingerprints=np.empty((len(ids),1),dtype='V32')
                for first in range(0,len(ids),4096):
                    block=canonical(reader[np.arange(first,min(first+4096,len(ids)))],min(4096,len(ids)-first),768)
                    for offset,x in enumerate(block):fingerprints[first+offset,0]=np.void(digest(x))
                grouped=_view(fingerprints,reader,ids,None,digest);classes=grouped['unique_output_addresses']+sum(int(k)-1 for k in grouped['duplicate_group_distinct_sources']);p=folder/'canonical-source-equivalence.json';write(p,bundle(p.with_suffix('.npz'),dict(**grouped,source_equivalence_classes=classes,duplicate_records_beyond_one_per_class=len(ids)-classes)));populations[role]=dict(source_equivalence=bind(p),rows=len(ids),source=population)
                def publish(name,x,named=False):
                    if x.ndim!=2 or len(x)!=len(ids) or x.dtype not in (np.dtype('float32'),np.dtype('float64')) or not np.isfinite(x).all():raise ValueError('FullfiniteFP32/FP64 numeric coordinates required')
                    for suffix,membership in [('raw',None)]+([('named',charts)] if named else []):
                        value=_view(x,reader,ids,membership,digest);value.update(output_dtype=str(x.dtype),output_dimensions=x.shape[1],scope='Exactnumeric equality ondeclared savedprecision, signedzeros equal; complete768Dcanonicalinput sourceclasses verified. Rawcoordinate andnamedchartaddresses separately. No tolerance/globalinjectivity/qualityclaim.');p=folder/(name+'-'+suffix+'.json');write(p,bundle(p.with_suffix('.npz'),value));records[role+'/'+name+'/'+suffix]=bind(p)
                    write(out/'progress.json',dict(role=role,last=name,completed=len(records),elapsed_seconds=time.monotonic()-start))
                for arm,assets in data['projection'].items():
                    e=array(assets['e']);v=array(assets['v']);publish(arm+'-raw32',array(assets['raw']));publish(arm+'-E16',e);publish(arm+'-capped-V16',v);publish(arm+'-product32-FP64',np.c_[e.astype(np.float64),v]);publish(arm+'-actual-root-input32',np.c_[e,v.astype(np.float32)]);publish(arm+'-root3-final',array(assets['root']))
                half=evaluation['half_training_projection'] if role=='train' else data['half_projection']
                for arm,assets in half.items():publish(arm+'-root3-half',array(assets['root']))
                for head in ('E_scale','E_radial','H_log','H_tangent'):
                    publish(head+'-actual-FP32-input32',array(data['features'][head]));publish(head+'-FP64-feature32',array(data['features_FP64'][head]));publish(head+'-raw-head3',array(heads['displayed'][role][head]['raw']),True);publish(head+'-framed-display3',array(heads['displayed'][role][head]['display']),True)
            finally:reader.close()
        write(out/'result.json',dict(status='complete',result=dict(inventories=records,populations=populations,scientific=spec['scientific'],training_projection=bind(spec['training_projection_result']),evaluation_projection=bind(spec['evaluation_projection_result']),heads=bind(spec['head_result']),scope='Everyfulltraining1M,cleanreference1M,dev4096,fitted512 population independently. Threewhole/factorcodes, actualrootinputs, half/finalroots, fourFP64/FP32headinputs andraw/namedraw/framedheads. No crosspopulationunion/crossmapaddress/pixeltolerance assertion.'),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise
if __name__=='__main__':main(sys.argv[1])
