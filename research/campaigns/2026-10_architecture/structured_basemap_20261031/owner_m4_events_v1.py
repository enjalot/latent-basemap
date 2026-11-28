"""Registered production M4 counter/cycle events; pilot namespaces excluded."""
import hashlib
import struct


def word(role,update,event,endpoint,attempt):
    tag=role.encode();payload=b'M4-R2-counter-v1\0'+struct.pack('<H',len(tag))+tag+struct.pack('<5Q',2026103042,update,event,endpoint,attempt)
    return int.from_bytes(hashlib.sha256(payload).digest()[:8],'little')


def draw(n,role,update,event,endpoint,attempt=0):
    limit=(1<<64)-((1<<64)%n)
    while True:
        value=word(role,update,event,endpoint,attempt);attempt+=1
        if value<limit:return value%n,attempt


def h_pack(update,left,right,weight,keys,n,np):
    selected=np.asarray([draw(len(left),'h/positive',update,event,0)[0] for event in range(512)],np.int64)
    a=left[selected];b=right[selected];negative=np.empty((512,3),np.int64)
    for i in range(512):
        for slot in range(3):
            attempt=0
            while True:
                target,attempt=draw(n,'h/negative',update,3*i+slot,1,attempt);key=int(a[i])*n+target;pos=np.searchsorted(keys,key)
                if target!=a[i] and (pos==len(keys) or keys[pos]!=key):negative[i,slot]=target;break
    return np.r_[a,np.repeat(a,3)],np.r_[b,negative.reshape(-1)],np.r_[weight[selected],np.zeros(1536,np.float32)]


def cycle_rows(rows,role,count,np):
    selected=[];cycle=0
    while sum(len(v) for v in selected)<count:
        seed=int.from_bytes(hashlib.sha256(b'M4-R2-cycle-v1\0'+role.encode()+struct.pack('<QQ',2026103042,cycle)).digest()[:16],'little')
        selected.append(rows[np.random.Generator(np.random.PCG64(seed)).permutation(len(rows))]);cycle+=1
    return np.concatenate(selected)[:count]


def head_events(update,anchors,targets,weights,owners,postings,keys,np):
    n=len(owners);aa=[];bb=[];ww=[];slots=[];positive=[];counts=[]
    for slot,a in enumerate(anchors[update*32:(update+1)*32]):
        kept=np.flatnonzero((targets[a]>=0)&(owners[np.maximum(targets[a],0)]==owners[a]));counts.append(len(kept))
        for neighbor in kept:
            aa.append(a);bb.append(targets[a,neighbor]);ww.append(weights[a,neighbor]);slots.append(slot);positive.append(True)
            for negslot in range(3):
                attempt=0
                while True:
                    choice,attempt=draw(len(postings[owners[a]]),'geometry/negative',update,slot*45+int(neighbor)*3+negslot,1,attempt)
                    b=postings[owners[a]][choice];key=int(a)*n+int(b);position=np.searchsorted(keys,key)
                    if b!=a and (position==len(keys) or keys[position]!=key):break
                aa.append(a);bb.append(b);ww.append(0.);slots.append(slot);positive.append(False)
    return dict(a=np.asarray(aa,np.int64),b=np.asarray(bb,np.int64),target=np.asarray(ww,np.float32),slots=np.asarray(slots,np.int64),positive=np.asarray(positive,bool),counts=np.asarray(counts,np.int64))


def tensors(pack,features,owners,np,torch):
    keys=np.r_[pack['a'],pack['b']];unique,inverse=np.unique(keys,return_inverse=True);n=len(pack['a'])
    return dict(features=features[torch.as_tensor(unique,device='cuda:0')],owners=torch.as_tensor(owners[unique],dtype=torch.int64,device='cuda:0'),
        left=torch.as_tensor(inverse[:n],device='cuda:0'),right=torch.as_tensor(inverse[n:],device='cuda:0'),targets=torch.as_tensor(pack['target'],device='cuda:0'),
        anchor_slots=torch.as_tensor(pack['slots'],device='cuda:0'),positive_kind=torch.as_tensor(pack['positive'],device='cuda:0'),positive_counts=torch.as_tensor(pack['counts'],device='cuda:0'))
