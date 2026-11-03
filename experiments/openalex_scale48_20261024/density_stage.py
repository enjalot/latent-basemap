"""Bind density inputs only after frozen coordinate and source producers complete."""
from .common import *
import sys
import numpy as np


def run(fit_path,source_path,registration,output,role=None):
    fit=read(fit_path);source=read(source_path)
    assert fit['status']=='complete' and source['status']=='complete'
    if role is None:b=fit['coordinates']
    elif role in fit.get('inference_roles',{}):b=fit['inference_roles'][role]['coordinates']
    elif role in fit.get('projection_roles',{}):b=fit['projection_roles'][role]
    else:b=fit['coordinates'][role]
    coordinates=bind(b['path']);assert coordinates['sha256']==b['sha256']
    a=np.load(b['path'],mmap_mode='r');assert len(a)>=source['reference_count'] and a.shape[1] in [2,3]
    immutable(registration,dict(coordinates=coordinates,source_radii=str(source_path),output=str(output),
        fit=bind(fit_path),source_radii_binding=bind(source_path),role=role,
        source=bind(Path(__file__)),registered_utc=now()))


if __name__=='__main__':run(*sys.argv[1:])
