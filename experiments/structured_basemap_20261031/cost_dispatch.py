"""Bind exact cost subregistrations and environment at the execution boundary."""
from .durable_common import *
import sys


def run(mode,ds,width=None):
    spec=read(ROOT/'jobs'/os.environ['STRUCTURED_JOB_ID']/'spec.json')
    for b in spec['sources']:checked(b)
    for b in spec.get('inherited_manifests',[]):checked(b)
    registration=checked(spec['subregistration'])
    if mode in ['fit','archive']:
        from . import cost_fit
        assert registration==cost_fit.REG
        for key,value in spec['sampler_environment'].items():os.environ[key]=value
        if mode=='fit':cost_fit.run(ds,width)
        else:
            for dep in spec['dependencies']:
                receipt=read(dep['path']);assert receipt['status']=='complete'
                for b in receipt.get('outputs',[]):checked(b)
            cost_fit.archive(ds,width)
    else:
        assert mode=='score'
        from . import cost_analysis,cost_score
        assert registration==cost_analysis.REG
        analysis=read(registration);score=read(checked(analysis['parent']))
        assert Path(analysis['parent']['path'])==cost_score.REG
        inherited=score['inherited'][ds]
        checked(inherited['evaluation']);checked(inherited['truth'])
        projection=read(PREV/'data'/ds/'projections-n4000000-v1/complete.json')
        for w,model in inherited['models'].items():assert projection['models'][f'w{w}-u650874']==model
        cost_analysis.run(ds)


if __name__=='__main__':run(*sys.argv[1:])
