"""UNADMITTED owned scratch retirement for bounded disposable B probes.

This stdlib helper grants no execution authority. A reviewed numerical caller
must authenticate the exact probe/tranche, reserve cleanup time, stop all
writers and persist its measurements first. It never handles production or
inherited paths. A killed cleanup leaves its durable inventory/intent for a
separately reviewed recovery; it does not silently restart or claim deletion.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat

from .durable_common import ROOT, bind, checked, immutable, mkdir_durable, now, read, sync_directory


MAX_FILES=256
MAX_INVENTORY_BYTES=2*1024**2


def canonical(path):
    path=Path(path)
    if not path.is_absolute() or path!=path.resolve():
        raise ValueError('An absolute canonical path with no symlink ancestry is required')
    return path


def regular_record(path,relative):
    """Hash exactly one owned regular file without following a final link."""
    initial=os.lstat(path)
    if not stat.S_ISREG(initial.st_mode) or initial.st_nlink!=1:
        raise ValueError('Pilot scratch may contain only unshared regular files')
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:
        before=os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink!=1:
            raise ValueError('Pilot scratch may contain only unshared regular files')
        if (initial.st_dev,initial.st_ino)!=(before.st_dev,before.st_ino):
            raise RuntimeError('Scratch path changed before opening')
        digest=hashlib.sha256()
        while True:
            block=os.read(fd,1024**2)
            if not block:break
            digest.update(block)
        after=os.fstat(fd)
        keys=('st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns','st_nlink')
        if any(getattr(before,key)!=getattr(after,key) for key in keys):
            raise RuntimeError('Scratch changed while its retirement identity was read')
        current=os.lstat(path)
        if any(getattr(after,key)!=getattr(current,key) for key in keys):
            raise RuntimeError('Scratch path no longer names the hashed file')
        return dict(relative_path=str(relative),sha256=digest.hexdigest(),
            bytes=after.st_size,device=after.st_dev,inode=after.st_ino,
            mtime_ns=after.st_mtime_ns,ctime_ns=after.st_ctime_ns)
    finally:os.close(fd)


def directory_identity(path):
    path=canonical(path);info=path.lstat()
    if not stat.S_ISDIR(info.st_mode):raise ValueError('Ordinary owned directory required')
    return dict(device=info.st_dev,inode=info.st_ino)


def inventory(scope):
    scope=canonical(scope)
    if not scope.is_dir() or scope.is_symlink():raise ValueError('Owned scratch directory required')
    files=[];directories=[];root_identity=directory_identity(scope)
    def traversal_error(error):raise error
    for parent,names,filenames in os.walk(scope,followlinks=False,onerror=traversal_error):
        parent=Path(parent)
        if canonical(parent)!=parent:raise ValueError('Scratch parent changed')
        for name in names:
            child=parent/name;info=child.lstat()
            if not stat.S_ISDIR(info.st_mode):raise ValueError('Scratch directory link or special file is forbidden')
            identity=directory_identity(child)
            if identity['device']!=root_identity['device']:raise ValueError('Scratch contains a mounted directory')
            directories.append(dict(relative_path=str(child.relative_to(scope)),**identity))
        for name in filenames:
            if len(files)>=MAX_FILES:raise ValueError('Pilot scratch inventory exceeds its finite file bound')
            child=parent/name
            record=regular_record(child,child.relative_to(scope))
            if record['device']!=root_identity['device']:raise ValueError('Scratch contains a mounted file')
            files.append(record)
    files.sort(key=lambda item:item['relative_path']);directories.sort(key=lambda item:item['relative_path'])
    result=dict(root_identity=root_identity,files=files,directories=directories,file_bytes=sum(item['bytes'] for item in files))
    if len(json.dumps(result,sort_keys=True).encode())>MAX_INVENTORY_BYTES:
        raise ValueError('Pilot retirement metadata exceeds its registered bound')
    return result


class PilotWorkspace:
    """One attempt's new scratch, with an immutable disjoint evidence scope.

    Only immediate, predeclared component directories are eligible for
    retirement. Caller-owned writers must be closed before each retirement.
    No hostile concurrent filesystem mutation or arbitrary Python isolation
    is claimed; actual supervisor ownership remains a separate gate.
    """
    def __init__(self,*,task_id,request,retained_root,scratch_root,components):
        if not task_id.startswith('B-') or '/' in task_id:raise ValueError('Exact B owner required')
        self.retained=canonical(retained_root);self.scratch=canonical(scratch_root)
        if any(not path.is_relative_to(ROOT/'phase-b') for path in (self.retained,self.scratch)):
            raise ValueError('Only newly owned phase-B numerical scopes are eligible')
        if self.retained.is_relative_to(self.scratch) or self.scratch.is_relative_to(self.retained):
            raise ValueError('Scratch and retained evidence must be disjoint')
        if not self.retained.is_dir() or self.scratch.exists():raise ValueError('Fresh scratch and established retained scope required')
        if (not isinstance(components,list) or not components or len(components)>16 or
            len(set(components))!=len(components) or any(not isinstance(name,str) or not name or
                not name.replace('-','').replace('_','').isalnum() or name.startswith('.') for name in components)):
            raise ValueError('Finite distinct immediate component directory names required')
        request_path=checked(request)
        registration=read(request_path)
        if (registration.get('kind')!='qualification' or registration.get('task_id')!=task_id or
            registration.get('artifact_root')!=str(self.retained) or registration.get('scratch_root')!=str(self.scratch) or
            registration.get('disposable_scratch_components')!=components):
            raise ValueError('Workspace differs from the exact registered disposable probe')
        self.components=tuple(components);self.task_id=task_id
        self._request_json=json.dumps(request,sort_keys=True,allow_nan=False)
        self._created={};self._retired={};self._retained_identity=directory_identity(self.retained)
        mkdir_durable(self.scratch);self._scratch_identity=directory_identity(self.scratch)
        ownership=dict(schema='architecture-disposable-pilot-ownership-v1',task_id=task_id,
            request=self.request,kind='qualification',retained_root=str(self.retained),scratch_root=str(self.scratch),
            retained_identity=self._retained_identity,scratch_identity=self._scratch_identity,
            components=list(self.components),created_utc=now(),
            policy='Every scratch-updated pilot model is disposable; no production continuation, inherited file or required production resume is owned by this helper.')
        immutable(self.retained/'scratch-ownership.json',ownership)
        self._ownership_json=json.dumps(bind(self.retained/'scratch-ownership.json'),sort_keys=True)

    @property
    def request(self):return json.loads(self._request_json)

    @property
    def ownership(self):return json.loads(self._ownership_json)

    def check_owner(self):
        checked(self.request);checked(self.ownership)
        if directory_identity(self.retained)!=self._retained_identity or directory_identity(self.scratch)!=self._scratch_identity:
            raise RuntimeError('Owned retained or scratch directory was replaced')

    def path(self,name):
        self.check_owner()
        if name not in self.components:raise ValueError('Unregistered scratch component')
        path=self.scratch/name
        if canonical(path)!=path:raise ValueError('Scratch component path changed')
        return path

    def create(self,name):
        path=self.path(name)
        if name in self._created or path.exists():raise FileExistsError('Scratch component must be created once by its owner')
        mkdir_durable(path)
        record=dict(schema='architecture-disposable-pilot-component-v1',task_id=self.task_id,
            ownership=self.ownership,component=name,path=str(path),directory_identity=directory_identity(path),created_utc=now())
        destination=self.retained/'components'/(name+'.json')
        immutable(destination,record)
        self._created[name]=json.dumps(dict(identity=record['directory_identity'],record=bind(destination)),sort_keys=True)
        return path

    def retire(self,name,evidence):
        """Delete only after frozen success/failure evidence and exact intent.

        An incomplete attempt may abandon its pilot state, but must explicitly
        say so in the preserved evidence. Absence of a production checkpoint is
        never converted into a completed fit or a scientific negative.
        """
        path=self.path(name);evidence_path=canonical(checked(evidence))
        if name not in self._created or name in self._retired:raise ValueError('Only this owner\'s unretired component is eligible')
        created=json.loads(self._created[name]);checked(created['record'])
        if directory_identity(path)!=created['identity']:raise RuntimeError('Scratch component directory was replaced')
        if not evidence_path.is_relative_to(self.retained):raise ValueError('Pilot evidence must be retained by this attempt')
        record=read(evidence_path)
        if (record.get('task_id')!=self.task_id or record.get('request')!=self.request or
            record.get('component')!=name or record.get('kind')!='qualification' or
            record.get('pilot_disposable') is not True or record.get('writers_closed') is not True or
            record.get('status') not in ('complete','failed','incomplete') or
            record.get('production_reuse_authorized') is not False):
            raise ValueError('Complete bounded success/failure evidence and closed writers required')
        if record['status']!='complete' and not record.get('failure_or_limit'):
            raise ValueError('Failed/incomplete pilot must preserve its actual cause')
        evidence_root=self.retained/'retirements'/name
        if evidence_root.exists():raise FileExistsError('An existing retirement requires separately reviewed recovery')
        mkdir_durable(evidence_root)
        measured=inventory(path)
        intent=dict(schema='architecture-disposable-pilot-retirement-v1',status='retirement_intended',
            task_id=self.task_id,request=self.request,ownership=self.ownership,creation=created['record'],
            component=name,scope=str(path),evidence=evidence,inventory=measured,created_utc=now(),
            reason='Only newly owned reconstructible qualification scratch; frozen measurements/failures retained. No production reuse.')
        immutable(evidence_root/'intent.json',intent)
        # Recheck the whole set before the first deletion. The owned scope is
        # quiescent; per-file checks additionally reject ordinary path changes.
        self.check_owner();checked(evidence)
        if directory_identity(path)!=created['identity'] or inventory(path)!=measured:
            raise RuntimeError('Scratch inventory changed after durable retirement intent')
        for item in measured['files']:
            target=path/item['relative_path']
            if regular_record(target,Path(item['relative_path']))!=item:
                raise RuntimeError('Scratch changed before its individual deletion')
            target.unlink();sync_directory(target.parent)
        for item in sorted(measured['directories'],key=lambda item:(item['relative_path'].count('/'),item['relative_path']),reverse=True):
            target=path/item['relative_path']
            if directory_identity(target)!={key:item[key] for key in ('device','inode')}:
                raise RuntimeError('Nested scratch directory changed during retirement')
            target.rmdir()
        self.check_owner()
        if directory_identity(path)!=created['identity']:raise RuntimeError('Scratch component changed during retirement')
        path.rmdir();sync_directory(self.scratch)
        completion=dict(schema='architecture-disposable-pilot-retirement-v1',status='retired',
            task_id=self.task_id,component=name,intent=bind(evidence_root/'intent.json'),
            removed_file_bytes=measured['file_bytes'],completed_utc=now())
        immutable(evidence_root/'complete.json',completion)
        self._retired[name]=json.dumps(bind(evidence_root/'complete.json'),sort_keys=True)
        return completion

    def close(self):
        """No automatic deletion: every created component must be retired."""
        self.check_owner()
        if set(self._created)!=set(self._retired):raise RuntimeError('Created component lacks its completed retirement receipt')
        retirements={name:json.loads(binding) for name,binding in self._retired.items()}
        for binding in retirements.values():checked(binding)
        if any(self.scratch.iterdir()):raise RuntimeError('Unretired pilot scratch remains; no closure is claimed')
        self.scratch.rmdir();sync_directory(self.scratch.parent)
        receipt=dict(schema='architecture-disposable-pilot-closure-v1',status='closed',task_id=self.task_id,
            ownership=self.ownership,retirements=retirements,
            never_created=[name for name in self.components if name not in self._created],completed_utc=now())
        immutable(self.retained/'scratch-closure.json',receipt)
        return receipt
