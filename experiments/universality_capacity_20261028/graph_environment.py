"""Bind the installed cuVS environment and requalify PCA there before retry."""
from .common import *
from .jobs import spec,enqueue
from . import sources
import sys,time

REG=ROOT/'registrations/U0-graph-environment-v2.json'
GRAPH_PYTHON='/data/latent-basemap/cuml-env/bin/python'

def register():
    from . import graphs
    immutable(REG,dict(status='registered',experiment_id='UC-U0-graph-environment-v2',campaign=bind(ROOT/'campaign.json'),source=bind(__file__),created_utc=now(),
        repair='FouroriginalgraphjobsfailedatimportbeforevectororgraphconstructionbecausecuVS/CuPyareinstalledintheexistingcuml-env,nottheneuralvenv. RerunwiththepinnedexistinggraphinterpreteronlyafteritsPCAreaderexactdigestqualification. Originalcostsretained;noqualitygate/graphparameterchanges.',
        original=bind(graphs.REG),reader=bind(sources.__file__),interpreter=GRAPH_PYTHON))
    for ds in ['openalex','monet']:
        out=ROOT/'reports'/f'graph-environment-{ds}-v2.json'
        enqueue(spec('03b-graph-env-'+ds,MODULE+'.graph_environment',['qualify',ds],python=GRAPH_PYTHON,threads=4,memory=4,seconds=900,disk=.01,
            outputs=[out],card='U0',experiment='UC-U0-graph-environment-v2',registration=REG,sources=[__file__,sources.__file__],category='preparation'))
        for n in [1000000,4000000]:
            old=read(ROOT/'specs'/f'04-graph-{ds}-{n}.job.json');old['id']=f'04b-graph-{ds}-{n}-env-v2';old['argv'][0]=GRAPH_PYTHON
            old['experiment_id']='UC-U0-graph-environment-v2';old['registration']=bind(REG);old['source_bindings'] += [bind(__file__)]
            enqueue(old,[dict(path=str(out),status='complete')])

def qualify(ds):
    import importlib.metadata
    t=time.monotonic();r=read(REG);checked(r['reader']);s=sources.Source(ds)
    x=s.role('train_A_1000000',20003).materialize()
    assert x.shape==(20003,768)
    versions={name:importlib.metadata.version(name) for name in ['numpy','scipy','cupy-cuda12x','cuvs-cu12']}
    immutable(ROOT/'reports'/f'graph-environment-{ds}-v2.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),
        executable=sys.executable,versions=versions,rows=20003,exact_pca_digest_checks=s.verified_rows,roles=bind(s.role_path),elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    s.close()

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
