"""Ordered CPU production of M2 normalization, RQ/URT books and registries."""
from pathlib import Path
import hashlib
import math
import struct
import sys
import time
import traceback

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_r4_assets_v1 import save_array


@njit(cache=False,fastmath=False,parallel=False)
def statistics(h,y):
    n=len(h);mh=np.zeros(16,np.float64);my=np.zeros(2,np.float64);square=0.
    for row in range(n):
        for j in range(16):
            value=np.float64(h[row,j]);mh[j]+=value;square+=value*value
        for j in range(2):my[j]+=np.float64(y[row,j])
    mh/=n;my/=n;vh=np.zeros(16,np.float64);vy=0.
    for row in range(n):
        for j in range(16):
            d=np.float64(h[row,j])-mh[j];vh[j]+=d*d
        for j in range(2):
            d=np.float64(y[row,j])-my[j];vy+=d*d
    return mh,vh/n,my,vy/(2*n),square/(16*n)


@njit(cache=False,fastmath=False,parallel=False)
def assign(residual,centers,margins=False):
    n=len(residual);codes=np.empty(n,np.int8);distance=np.empty(n,np.float64);margin=np.full(n,np.inf,np.float64)
    for row in range(n):
        dd=np.empty(16,np.float64);best=np.inf;winner=0
        for center in range(16):
            total=0.
            for j in range(16):
                delta=residual[row,j]-np.float64(centers[center,j]);square=delta*delta;total=total+square
            dd[center]=total
            if total<best:best=total;winner=center
        codes[row]=winner;distance[row]=best
        if margins:
            for center in range(16):
                norm=0.
                for j in range(16):
                    d=np.float64(centers[center,j])-np.float64(centers[winner,j]);norm=norm+d*d
                if norm>0:
                    value=(dd[center]-best)/(2*math.sqrt(norm))
                    if value<margin[row]:margin[row]=value
    return codes,distance,margin


@njit(cache=False,fastmath=False,parallel=False)
def means(residual,codes):
    total=np.zeros((16,16),np.float64);counts=np.zeros(16,np.int64)
    for row in range(len(residual)):
        c=codes[row];counts[c]+=1
        if c:
            for j in range(16):total[c,j]+=residual[row,j]
    centers=np.zeros((16,16),np.float32)
    for c in range(1,16):
        if counts[c]:
            for j in range(16):centers[c,j]=np.float32(total[c,j]/counts[c])
    return centers,counts


@njit(cache=False,fastmath=False,parallel=False)
def carry(residual,centers,codes):
    result=np.empty_like(residual)
    for row in range(len(residual)):
        for j in range(16):result[row,j]=residual[row,j]-np.float64(centers[codes[row],j])
    return result


def fit_book(residual,ids,hashes,name,passes=20):
    begun=time.monotonic();n=len(residual);centers=np.zeros((16,16),np.float32)
    if not n:return centers,dict(name=name,rows=0,passes=[],empty=True,seconds=time.monotonic()-begun)
    panel=np.sort(np.argsort(hashes,kind='stable')[:min(65536,n)])
    seed=int.from_bytes(hashlib.sha256(b'M2-R2-book-seed-v1\0'+struct.pack('<Q',42)+name.encode()).digest()[:16],'little')
    rng=np.random.PCG64(seed);panel_r=residual[panel]
    # Reserved zero participates from the first seeding draw; unfilled zeros
    # duplicate it and therefore do not alter the nearest-distance law.
    for c in range(1,16):
        _,dist,_=assign(panel_r,centers)
        cumulative=np.cumsum(dist,dtype=np.float64);total=float(cumulative[-1])
        if total==0:break
        u=(int(rng.random_raw())>>11)/(1<<53);value=u*total
        if value>=total:value=np.nextafter(total,0.)
        selected=int(np.searchsorted(cumulative,value,side='right'))
        centers[c]=panel_r[selected].astype(np.float32)
    initial=centers.copy();history=[];previous=None
    for iteration in range(passes):
        t=time.monotonic();codes,dist,_=assign(residual,centers);new,counts=means(residual,codes)
        empty=np.flatnonzero(counts[1:]==0)+1
        if len(empty):
            farthest=np.argsort(-dist,kind='stable')
            for j,c in enumerate(empty):new[c]=residual[farthest[j if j<len(farthest) else 0]].astype(np.float32)
        same=previous is not None and np.array_equal(codes,previous)
        history.append(dict(pass_number=iteration+1,rows=n,distortion_mean=float(dist.mean()),counts=counts.tolist(),empty_repaired=empty.tolist(),unchanged_assignments=bool(same),seconds=time.monotonic()-t))
        centers=new;previous=codes
        if same:break
    final,dist,_=assign(residual,centers)
    if not np.isfinite(centers).all() or not np.isfinite(dist).all():raise FloatingPointError('Nonfinite book state')
    return centers,dict(name=name,rows=n,passes=history,initial_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),final_assignment_sha256=hashlib.sha256(final.tobytes()).hexdigest(),final_distortion_mean=float(dist.mean()),panel_ids_sha256=hashlib.sha256(ids[panel].tobytes()).hexdigest(),duplicate_centers=16-len(np.unique(centers,axis=0)),seconds=time.monotonic()-begun)


def route(h,books,kind):
    residual=h.astype(np.float64);codes=np.empty((len(h),3),np.int8);margins=np.empty((len(h),3),np.float64)
    for stage in range(3):
        labels=np.zeros(len(h),np.int32) if stage==0 else codes[:,0].astype(np.int32) if stage==1 else 16*codes[:,0].astype(np.int32)+codes[:,1]
        if kind=='shared':labels.fill(0)
        for label in np.unique(labels):
            rows=np.flatnonzero(labels==label)
            book=books[stage] if kind=='shared' else books[0 if stage==0 else 1+int(label) if stage==1 else 17+int(label)]
            cc,dd,mm=assign(residual[rows],book,True)
            codes[rows,stage]=cc;margins[rows,stage]=mm;residual[rows]=carry(residual[rows],book,cc)
    paths=np.column_stack((1+codes[:,0].astype(np.int32),17+16*codes[:,0].astype(np.int32)+codes[:,1],273+256*codes[:,0].astype(np.int32)+16*codes[:,1].astype(np.int32)+codes[:,2]))
    return codes,paths,margins,residual


def registry(paths,families,a,b):
    row_counts=np.zeros(4369,np.int64);family_counts=np.zeros(4369,np.int64);edge_counts=np.zeros(4369,np.int64)
    if np.any(families<0) or np.any(families>=2**32):raise ValueError('Family packing outside uint32')
    for level in range(3):
        p=paths[:,level];row_counts+=np.bincount(p,minlength=4369)
        unique=np.unique(p.astype(np.uint64)*np.uint64(2**32)+families.astype(np.uint64))
        family_counts+=np.bincount((unique//np.uint64(2**32)).astype(np.int64),minlength=4369)
        same=p[a]==p[b];edge_counts+=np.bincount(p[a[same]],minlength=4369)
    active=(row_counts>=128)&(family_counts>=16)&(edge_counts>=64);active[0]=True
    for p in range(17,273):active[p]&=active[1+(p-17)//16]
    for p in range(273,4369):active[p]&=active[17+(p-273)//16]
    return dict(active=active,rows=row_counts,families=family_counts,edges=edge_counts)


def produce(spec,out):
    data=read(spec['source_result'])['result'];parents=read(spec['parents_result'])['result']
    if not parents['complete_production_features']:raise ValueError('Full canonical parent features required')
    def array(b):return np.load(checked(b),allow_pickle=False)
    h=array(parents['features']['train']['g16']);y=array(parents['features']['train']['f0_2'])
    ids=array(data['roles']['train']['ids']);families=array(data['roles']['train']['families'])
    if len(ids)!=1000000 or not np.all(ids[1:]>ids[:-1]):raise ValueError('Ordered complete A1M required')
    started=time.monotonic();mh,vh,my,vy,raw=statistics(h,y);rms=math.sqrt(float(raw));sigma=max(math.sqrt(float(vy)),1e-6)
    denom=np.maximum(np.array([math.sqrt(float(v)) for v in vh],np.float64),1e-6*max(1.,rms))
    stats=dict(mean_h=save_array(out/'retained/mean-h.npy',mh),denom_h=save_array(out/'retained/denom-h.npy',denom),mean_y=save_array(out/'retained/mean-y.npy',my),sigma=sigma,raw_h_rms=rms,statistics_seconds=time.monotonic()-started)
    normalized={};norm_h={}
    for name,values in parents['features'].items():
        hh=((array(values['g16']).astype(np.float64)-mh)/denom).astype(np.float32)
        yy=((array(values['f0_2']).astype(np.float64)-my)/sigma).astype(np.float32)
        if not np.isfinite(hh).all() or not np.isfinite(yy).all():raise FloatingPointError('Nonfinite standardized parent features')
        normalized[name]=dict(h=save_array(out/'retained'/f'{name}-h.npy',hh),yhat=save_array(out/'retained'/f'{name}-yhat.npy',yy),root=values['f0_2']);norm_h[name]=hh
    started=time.monotonic();hashes=np.empty(len(ids),dtype='V32')
    for row,identifier in enumerate(ids):hashes[row]=np.void(hashlib.sha256(b'M2-R2-book-panel-v1\0'+struct.pack('<Q',int(identifier))).digest())
    hash_seconds=time.monotonic()-started
    shared=np.zeros((3,16,16),np.float32);history={};residual=norm_h['train'].astype(np.float64)
    for stage in range(3):
        shared[stage],record=fit_book(residual,ids,hashes,f'RQ/{stage}')
        history[f'RQ/{stage}']=record;cc,_,_=assign(residual,shared[stage]);residual=carry(residual,shared[stage],cc)
        write(out/'progress.json',dict(completed=list(history),last=record))
        save_array(out/'retained'/f'shared-books-stage{stage+1}.npy',shared)
    unshared=np.zeros((273,16,16),np.float32);unshared[0]=shared[0]
    residual=norm_h['train'].astype(np.float64);first,_,_=assign(residual,unshared[0]);residual=carry(residual,unshared[0],first);second=np.zeros(len(ids),np.int8)
    for c1 in range(16):
        rows=np.flatnonzero(first==c1);name=f'URT/1/{c1}'
        unshared[1+c1],history[name]=fit_book(residual[rows],ids[rows],hashes[rows],name)
        cc,_,_=assign(residual[rows],unshared[1+c1]);second[rows]=cc;residual[rows]=carry(residual[rows],unshared[1+c1],cc)
        write(out/'progress.json',dict(completed=list(history),last=history[name]))
    for c1 in range(16):
        for c2 in range(16):
            rows=np.flatnonzero((first==c1)&(second==c2));name=f'URT/2/{c1}/{c2}'
            unshared[17+16*c1+c2],history[name]=fit_book(residual[rows],ids[rows],hashes[rows],name)
        write(out/'progress.json',dict(completed=list(history),last=history[name]))
    book_bindings=dict(RQ=save_array(out/'retained/RQ-books.npy',shared),URT=save_array(out/'retained/URT-books.npy',unshared))
    a=array(data['graph']['a']);b=array(data['graph']['b']);w=array(data['graph']['weight']);routes={};registries={}
    for kind,books in [('RQ',shared),('URT',unshared)]:
        routes[kind]={}
        for role,hh in norm_h.items():
            cc,pp,mm,rr=route(hh,books,'shared' if kind=='RQ' else 'unshared')
            routes[kind][role]={k:save_array(out/'retained'/f'{kind}-{role}-{k}.npy',v) for k,v in [('codes',cc),('paths',pp),('margins',mm)]}
            if role=='train':
                reg=registry(pp,families,a,b)
                registries[kind]={k:save_array(out/'retained'/f'{kind}-registry-{k}.npy',v) for k,v in reg.items()}
    pp=array(routes['RQ']['train']['paths']);active=array(registries['RQ']['active']);rho=np.full(4369,max(1e-6,1e-3*sigma),np.float64);eligible={}
    delta=y[a].astype(np.float64)-y[b].astype(np.float64);dist=np.sqrt(delta[:,0]*delta[:,0]+delta[:,1]*delta[:,1])
    for level in range(3):
        p=pp[:,level];take=np.flatnonzero((p[a]==p[b])&active[p[a]])
        if not len(take):raise ValueError('Registered M2 level has no active positive task: '+str(level+1))
        prefix=p[a[take]]
        for owner in np.unique(prefix):
            edges=take[prefix==owner];order=np.argsort(dist[edges],kind='stable');edges=edges[order]
            cum=np.cumsum(w[edges].astype(np.float64));median=dist[edges[np.searchsorted(cum,.5*cum[-1],side='left')]]
            rho[owner]=max(rho[owner],float(median))
        eligible[str(level+1)]=dict(edges=save_array(out/'retained'/f'level{level+1}-edges.npy',take.astype(np.int32)),prefix=save_array(out/'retained'/f'level{level+1}-prefix.npy',prefix.astype(np.int32)),cdf=save_array(out/'retained'/f'level{level+1}-cdf.npy',np.cumsum(w[take].astype(np.float64))))
    np.save(out/'retained/rho.npy',rho,allow_pickle=False)
    write(out/'retained/book-history.json',history)
    return dict(scientific=spec['scientific'],source=bind(spec['source_result']),parents=bind(spec['parents_result']),statistics=stats,normalized=normalized,books=book_bindings,routes=routes,registries=registries,rho=bind(out/'retained/rho.npy'),eligible=eligible,hash_seconds=hash_seconds,book_history=bind(out/'retained/book-history.json'),new_training_rows=1000000,scope='Training-only codebook fitting. No development retrieval outcome or codebook/seed/level selection.')


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);guard=threadpool_limits(1);started=time.monotonic()
    try:
        result=produce(spec,out);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
