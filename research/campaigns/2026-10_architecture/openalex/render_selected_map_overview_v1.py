"""Qualitative views of the same5K development papers; no new fitting or scoring."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
import hashlib,json,shutil,textwrap
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
ROOT=C.parent.parent
OUT=C/'selected-map-overview-v1'


def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def run():
    assert not OUT.exists()
    selected_review=C/'partial-dose-extension-v1/post-completion-review-v1.json'
    review=read(selected_review);assert review['status']=='passed'
    selected=review['selected_exploratory_development_maps']
    metadata_path=ROOT/'validation/query-metadata.json';metadata=read(metadata_path)
    np.testing.assert_array_equal([v['store_row'] for v in metadata],np.arange(250000,255000))
    np.testing.assert_array_equal([v['row'] for v in metadata],np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    fields=[v['field'] or 'Unknown' for v in metadata]
    counts=Counter(fields);top=[k for k,n in counts.most_common(8)]
    palette=['#2878b5','#e38c25','#3c9957','#cf5254','#8a64af','#99744b','#32a9bd','#9a9c30']
    field_colors=dict(zip(top,palette));field_colors['Other fields']='#a5a5a5'
    colors=np.array([field_colors.get(f,field_colors['Other fields']) for f in fields])
    order=np.random.default_rng(2026101843).permutation(5000)
    records=[]

    def load(d,kind):
        if kind=='selected':
            p=Path(selected[str(d)]['coordinates']);expected=selected[str(d)]['coordinate_sha256']
            label=f'Selected placement · {int(selected[str(d)]["key"].split("-i")[1])} steps'
        else:
            if kind=='native':p=C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy';label='Native neural model · 300K'
            elif kind=='affine':p=C/f'support4m-refinement-v2/maps/{d}d/affine/coordinates.f32.npy';label='Short t-SNE + 4M affine placement'
            else:assert d==2;p=C/'density-2m-v1/maps/provider/coordinates.f32.npy';label='Supplied 2D map'
            receipt=read(p.parent/'complete.json');assert receipt['status']=='complete'
            expected=receipt['coordinate_sha256']
        assert sha(p)==expected
        a=np.load(p,mmap_mode='r');assert a.shape==(2005000,d) and a.dtype==np.float32
        queries=np.array(a[2000000:]);assert np.isfinite(queries).all()
        records.append({'dimension':d,'kind':kind,'label':label,'source':str(p),'source_sha256':expected,
                        'development_coordinates':queries.tolist(),'map_row_range':[2000000,2005000]})
        return queries,label

    handles=[Line2D([0],[0],marker='o',linestyle='',color=field_colors[f],markersize=5,
                    label=textwrap.fill(f,35)) for f in top+['Other fields']]
    OUT.mkdir();shutil.copy2(__file__,OUT/'render.py')
    fig,axes=plt.subplots(2,2,figsize=(12,11))
    for ax,kind in zip(axes.ravel(),['native','affine','selected','provider']):
        points,label=load(2,kind);xy=points[order]
        ax.scatter(xy[:,0],xy[:,1],c=colors[order],s=4,alpha=.6,linewidths=0,rasterized=True)
        ax.set_title(label,fontsize=11);ax.set_aspect('equal',adjustable='box')
        ax.set_xticks([]);ax.set_yticks([])
        ax.spines[['top','right','bottom','left']].set_visible(False)
    fig.suptitle('OpenAlex2D · the same5,000 development papers in each map',fontsize=14)
    fig.legend(handles=handles,loc='lower center',ncols=3,bbox_to_anchor=(.5,.035),fontsize=8)
    fig.text(.5,.018,'Colors show OpenAlex fields. Each panel uses its own coordinate scale; positions are not aligned across panels.',ha='center',fontsize=9)
    fig.text(.5,.002,'Qualitative view only. Provider fitting membership is unknown. No final-test papers shown.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.19,1,.96))
    for ext in ['png','svg']:fig.savefig(OUT/f'maps-2d.{ext}',dpi=180)
    plt.close(fig)
    fig=plt.figure(figsize=(15,7.4))
    for i,kind in enumerate(['native','affine','selected'],1):
        ax=fig.add_subplot(1,3,i,projection='3d');points,label=load(3,kind);xyz=points[order]
        ax.scatter(xyz[:,0],xyz[:,1],xyz[:,2],c=colors[order],s=4,alpha=.6,linewidths=0,depthshade=False,rasterized=True)
        ranges=np.ptp(points,axis=0);center=(points.max(0)+points.min(0))/2;radius=max(ranges)/2
        for setter,value in zip([ax.set_xlim,ax.set_ylim,ax.set_zlim],center):setter(value-radius,value+radius)
        ax.set_box_aspect((1,1,1));ax.set_proj_type('ortho');ax.view_init(elev=20,azim=-60)
        ax.set_title(label,fontsize=10);ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([])
    fig.suptitle('OpenAlex3D · the same5,000 development papers, viewed from one fixed direction',fontsize=14)
    fig.legend(handles=handles,loc='lower center',ncols=3,bbox_to_anchor=(.5,.04),fontsize=8)
    fig.text(.5,.018,'Equal coordinate scaling within each3D panel. Field colors match the2D view. This view does not replace neighborhood metrics.',ha='center',fontsize=9)
    fig.text(.5,.001,'No supplied3D map is available. Reused development papers only; final tests remain sealed.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.26,1,.92))
    for ext in ['png','svg']:fig.savefig(OUT/f'maps-3d.{ext}',dpi=180)
    plt.close(fig)
    data={'utc':datetime.now(timezone.utc).isoformat(),'records':records,'query_store_rows':list(range(250000,255000)),
        'field_counts':dict(counts),'field_colors':field_colors,'drawing_order_seed':2026101843,
        'metadata_sha256':sha(metadata_path),'selected_review_sha256':sha(selected_review),
        'source_sha256':sha(OUT/'render.py'),'final_test_queries_used':False,'new_scores_or_training':False}
    (OUT/'plot-data.json').write_text(json.dumps(data,indent=2)+'\n')
    (OUT/'render-receipt.json').write_text(json.dumps({'files':{p.name:sha(p) for p in OUT.iterdir()},
        'visual_review_pending':True,'scores_changed':False},indent=2)+'\n')
    print(OUT)


if __name__=='__main__':run()
