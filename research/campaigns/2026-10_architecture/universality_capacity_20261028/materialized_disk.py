"""Account active stage peak storage without counting owned checkpoints twice."""
from .common import *
from datetime import datetime
import math,re,stat,subprocess

REG=ROOT/'registrations/operations-materialized-disk-v26.json'


def eligible_inodes(active,owners):
    """Birth-time and single-link evidence exclude inherited and shared bytes."""
    eligible={};proof=[]
    for state in active:
        name=state['id'];owner=owners.get(name)
        if not owner or not state.get('started_utc'):continue
        spec=state['spec']
        if read(checked(owner['spec']))!=spec:continue
        folder=Path(owner['directory'])
        if str(folder/'fit.json') not in spec['expected_outputs']:continue
        start=int(datetime.fromisoformat(state['started_utc']).timestamp())
        paths=[p for p in folder.glob('ckpt-step*.pt') if re.fullmatch(r'ckpt-step[0-9]+\.pt',p.name)]
        if not paths:continue
        # GNU stat supplies filesystem birth time, which touching an inherited
        # file cannot change. A missing field or racing unlink gets no credit.
        result=subprocess.run(['/usr/bin/stat','--printf=%d %i %h %W %n\n','--',*map(str,paths)],capture_output=True,text=True,timeout=10)
        if result.returncode:continue
        for line in result.stdout.splitlines():
            fields=line.split(' ',4)
            if len(fields)!=5:continue
            dev,ino,links,born=map(int,fields[:4]);path=Path(fields[4])
            if links!=1 or born<=start or born>int(datetime.now(timezone.utc).timestamp())+1:continue
            if path.parent!=folder or not re.fullmatch(r'ckpt-step[0-9]+\.pt',path.name):continue
            identity=(dev,ino)
            if identity in eligible:
                eligible[identity]=None;continue
            eligible[identity]=(name,str(path))
            proof.append(dict(job=name,path=str(path),device=dev,inode=ino,links=links,birth_unix_seconds=born,stage_started_utc=state['started_utc']))
    return eligible,proof


def snapshot(roots,active,eligible):
    """Each inode contributes once to both physical use and any deduction."""
    allocated=1024**2;materialized={s['id']:0 for s in active}
    for root in roots:
        seen=set()
        for base,dirs,files in os.walk(root,followlinks=False):
            for name in files:
                path=Path(base)/name
                try:s=os.lstat(path)
                except FileNotFoundError:continue
                key=(s.st_dev,s.st_ino)
                if key in seen:continue
                seen.add(key);size=s.st_blocks*512;allocated+=size
                ownership=eligible.get(key)
                if ownership and ownership[1]==str(path) and s.st_nlink==1 and stat.S_ISREG(s.st_mode):
                    materialized[ownership[0]]+=size
    reserved={s['id']:math.ceil(s['spec']['disk_gib']*GIB) for s in active}
    credit={name:min(size,reserved[name]) for name,size in materialized.items()}
    return dict(allocated_bytes=allocated,full_active_reservation_bytes=sum(reserved.values()),materialized_checkpoint_bytes=materialized,
        credited_bytes_by_job=credit,credited_bytes=sum(credit.values()),
        peak_reserved_bytes=allocated+sum(reserved.values())-sum(credit.values()))


def usage(root,active):
    # Absence of the qualified operational registration preserves the old,
    # conservative full-reservation behavior.
    owners={};qualification=None
    if REG.exists():
        r=read(REG);checked(r['source']);qualification=checked(r['qualification'])
        assert read(qualification)['status']=='passed'
        owners=r['approved_owners']
    eligible,proof=eligible_inodes(active,owners)
    result=snapshot([root,SECONDARY,DOCS,RUNTIME],active,eligible)
    result['ownership_evidence']=proof;result['registration']=bind(REG) if REG.exists() else None
    return result
