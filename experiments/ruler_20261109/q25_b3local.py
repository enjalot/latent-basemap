"""B3 extra (frame-free): per-level error of kept vs new fine centroids under the half network and the refit network,
and each new centroid's distance to the mean position of its 15 nearest kept centroids (by vector), in median gaps."""
import sys, json, numpy as np
from scipy.spatial import cKDTree
Q='/data2/latent-basemap-research/ruler-20261109/q25'
for s in sys.argv[1:]:
    d=f'{Q}/lance-{s}-grown'; G=np.load(d+'/train.f32.npy'); z=np.load(d+'/b3.npz'); nk=len(z['kept_fine']); new=np.arange(nk,len(G))
    rng=np.random.default_rng(5); kept=np.sort(rng.choice(nk, len(new), replace=False)); n01=max(int(len(G)*.001),15); rec={}
    for name in ('half-net','refit-net'):
        W=np.load(f'{d}/pos-{name}.npy'); tree=cKDTree(W); gap=np.median(tree.query(W[::37],k=2)[0][:,1])
        for grp,ids in (('new',new),('kept',kept)):
            _,I=tree.query(W[ids],k=101,workers=12); I=I[:,1:]; si=np.empty(I.shape,np.float32); t01=np.empty(len(ids))
            for a in range(0,len(ids),256):
                sm=G[ids[a:a+256]]@G.T; sm[np.arange(len(sm)),ids[a:a+256]]=-9; t01[a:a+256]=np.partition(sm,-n01,axis=1)[:,-n01]; si[a:a+256]=np.take_along_axis(sm,I[a:a+256],1)
            rec[f'{name} {grp} top01_k15']=round(100*float((si[:,:15]>=t01[:,None]).mean()),1); rec[f'{name} {grp} top01_k100']=round(100*float((si[:,:100]>=t01[:,None]).mean()),1)
        kn=np.concatenate([np.argsort(-(G[new[a:a+512]]@G[:nk].T),axis=1)[:,:15] for a in range(0,len(new),512)])
        dd=np.linalg.norm(W[new]-W[kn].mean(1),axis=1)/gap; rec[f'{name} new-to-15-kept-neighbors median gaps']=round(float(np.median(dd)),2)
    print(s, json.dumps(rec)); json.dump(rec, open(d+'/b3-local.json','w'), indent=1)
