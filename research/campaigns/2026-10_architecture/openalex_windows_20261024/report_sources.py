"""Named, condition-separated sources for the campaign's final narrative."""
from .common import *

PARENT='scale2m-N2-metis256-s42-tsne15_heavy-s42'
CHILD=PARENT+'-nested_uniform-r90-b512-children-s42'
VOXEL='scale2m-N3-metis256extruded-s42-tsne15_heavy-s42'
SMALL_BEST='oa-2000000-N2-common-v3-potts2-s42-tsne15_heavy-s42-swap_semantic-p512-s42-trustfermi_tau0.1-r1-u8192-s42'
SMALL_3D='oa-2000000-N3-common-v3-metis32extruded-s42-tsne15_heavy-s42-chain2-e512-s42-trustfermi_tau0.1-r1-u8192-s42'
PANELS=['heldout-1000000','projection-8000000','mixed-10000000']

def small(name):return ROOT/'scores'/name/'v2/summary.json'
def scale(name,method,panel='projection-8000000'):return ROOT/'scale-scores'/name/method/panel/'summary.json'
def report(tag):return ROOT/'reports'/f'{tag}-scale-comparison-v1.json'
def link(label,path):return f'[{label}]({path})'
def pct(value):return f'{100*value:.3f}'
def table(rows):
    lines=['| Method | Recall@15 | Recall@250 | Recall@2000 |','|---|---:|---:|---:|']
    for label,path in rows:
        s=read(path);assert s['status']=='complete'
        lines.append('| '+link(label,path)+' | '+' | '.join(pct(v)+'%' for v in s['global_recall'][:3])+' |')
    return '\n'.join(lines)
def comparison(tag,name,control,index=0):
    r=next(v for v in read(report(tag))['records'] if v['name']==name);c=r['comparisons'][control]
    return f"{100*c['difference'][index]:+.3f} pp [{100*c['ci95'][index][0]:+.3f}, {100*c['ci95'][index][1]:+.3f}]"

SMALL_ROWS=[('Corrected 2M neural parent',small('oa-2000000-N2-common-v3')),
 ('One global heavy-tail chart',small('oa-2000000-N2-common-v3-kd1-tsne15_heavy-s42')),
 ('Kmeans 128 + heavy-tail charts',small('oa-2000000-N2-common-v3-kmeans128-tsne15_heavy-s42')),
 ('METIS 128 + heavy-tail charts',small('oa-2000000-N2-common-v3-metis128-s42-tsne15_heavy-s42')),
 ('METIS 64 source-graph windows',small('oa-2000000-N2-common-v3-metis64-s42-tsne15_heavy-s42')),
 ('Potts communities + slots + occupancy, 2D',small(SMALL_BEST)),
 ('Extruded graph windows + slots + occupancy, 3D',small(SMALL_3D))]
JOINT1_ROWS=[('Warm 250',scale('joint1m-N2-fixed512-density250-bh-s42','joint250',PANELS[0])),
 ('Cold 1000',scale('joint1m-N2-fixed512-cold1000-bh-s42','joint1000',PANELS[0])),
 ('Warm + original particle occupancy',scale('joint1m-fixed512-fermi-particle-u8192-s42','jointfermi',PANELS[0])),
 ('Cold + corrected full occupancy',scale('joint1m-fixed512-cold1000-fermi-linear_lr-u65536-s42','jointfermi',PANELS[0]))]
JOINT8_ROWS=[('Warm 250',scale('joint8m-N2-fixed512-density250-bh-s42','joint250')),
 ('Warm + original occupancy',scale('joint8m-fixed512-fermi-particle-u8192-s42','jointfermi')),
 ('Warm + lower rate, 8192 updates',scale('joint8m-fixed512-fermi-exposure-linear_lr-u8192-s42','jointfermi')),
 ('Warm + lower rate, 65536 updates',scale('joint8m-fixed512-fermi-exposure-linear_lr-u65536-s42','jointfermi')),
 ('Cold 1000',scale('joint8m-N2-fixed512-cold1000-bh-s42','joint1000')),
 ('Cold + full occupancy, seed 42',scale('joint8m-fixed512-cold1000-fermi-linear_lr-u65536-s42','jointfermi')),
 ('Cold + full occupancy, seed 43',scale('joint8m-fixed512-cold1000-fermi-linear_lr-u65536-s43','jointfermi'))]
INSERT_ROWS=[('Corrected 2M neural parent',scale('scale2m-N2-adaptive256-coarse-control','coarse')),
 ('UMAP tile + nearest anchor',scale('scale2m-N2-adaptive256-umap60-s42','mean1')),
 ('METIS heavy-tail + nearest anchor',scale(PARENT,'mean1')),
 ('METIS heavy-tail + BCE insertion, 2D',scale(PARENT,'world_bce256')),
 ('METIS heavy-tail + source offsets, 2D',scale(PARENT,'micro_source10')),
 ('Extruded heavy-tail + source offsets, 3D',scale(VOXEL,'micro_source01')),
 ('3D query loss with one-eighth correction',scale(VOXEL,'queryfermi3_shrink_0125'))]
