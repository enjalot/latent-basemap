"""Reviewed actual-support context shared by frozen insertion methods."""
from .common import *
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
from experiments.openalex_windows_20261024.scale_place_v2 import pair_sum
import numpy as np


def context(name):
    fp=ROOT/'fits'/name/'fit.json';fit=read(fp);m=fit['training_rows']
    assert m in (2000000,4000000) and fit['fitted_rows']==m
    assert not fit['query_interactions'] and fit['query_rows_in_affinities']==fit['query_rows_in_repulsion']==0
    for key in ['coordinates','partition']:assert bind(fit[key]['path'])==fit[key]
    pf=Path(fit['partition']['path']);p=read(pf);assert p['training_rows']==m
    cp=pf.parent/'coarse-parent.json';coarse=read(cp)
    assert coarse['status']=='complete' and coarse['partition']==bind(pf)
    assert coarse['training_only_owner_fit'] and coarse['independent_query_owner_votes']
    parent={'receipt':bind(cp),'roles':{r:v['coordinates'] for r,v in coarse['roles'].items()}}
    for b in parent['roles'].values():assert bind(b['path'])==b
    base=np.load(parent['roles'][f'train_{m//1000000}m']['path'],mmap_mode='r')
    tc=np.load(fit['coordinates']['path'],mmap_mode='r');assert len(tc)==len(base)==m
    geo=Rectangles(p);owner=geo.route(base)[0]
    np.testing.assert_array_equal(owner[:,1],np.load(p['owner']['path']));assert not owner[:,0].any()
    np.testing.assert_array_equal(geo.route(tc)[0],owner)
    anchors={}
    for role in ['dev_queries','ref_heldout','proj_8m']:
        ap=(ROOT/'anchors-4m' if m==4000000 else PRIOR/'anchors-2m')/'openalex-denseon'/f'{role}.json'
        a=read(ap);assert a['status']=='complete' and a['source_anchor_training_rows']==m
        anchors[role]=a
    manifest={'anchors':anchors,'training_rows':m}
    return manifest,fp,fit,p,geo,parent,base,tc,owner


def features(m,role,first,count):
    root=WINDOW/'data/anchor-features' if m==2000000 else ROOT/'data/anchor-features-4m'
    return root/f'{role}.{first:08d}-{count}.gram120.f32.json'
