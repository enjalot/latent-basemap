"""UNADMITTED supervised stage environment with physical-device witnesses.

Read-only driver queries are part of the admitted stage's CPU/wall cost.
The graph stage records the same physical host/GPU metadata without opening
a CUDA context. This module supplies no admission or placement permission.
"""
import csv
import io
import platform
import re
from pathlib import Path
import subprocess

from .durable_common import bind,checked
from .p1_pipeline_v1 import environment_witness as base_witness


SMI=Path('/usr/bin/nvidia-smi')


def normalized_uuid(value):
    value=str(value).lower()
    if value.startswith('gpu-'):value=value[4:]
    groups=value.split('-')
    if (list(map(len,groups))!=[8,4,4,4,12] or
        any(c not in '0123456789abcdef' for c in ''.join(groups))):
        raise ValueError('A complete physical GPU UUID is required')
    return value


def validate_declaration(spec):
    """Metadata-only prerequisite, before resolving large stage inputs."""
    declared=spec.get('environment_executables',{})
    if (not isinstance(declared,dict) or set(declared)!={'nvidia_smi'} or
        not isinstance(declared['nvidia_smi'],dict) or set(declared['nvidia_smi'])!={'path','sha256'} or
        declared['nvidia_smi']['path']!=str(SMI) or declared['nvidia_smi'] not in spec['sources']):
        raise ValueError('Predeclared source-bound GPU query executable required')
    return declared['nvidia_smi']


def environment_witness(spec,np,torch):
    result=base_witness(spec,np,torch)
    executable=dict(validate_declaration(spec))
    if checked(executable)!=SMI:
        raise ValueError('Only the prospectively registered physical GPU query path is permitted')
    response=subprocess.run([str(SMI),'--id=0',
        '--query-gpu=index,uuid,pci.bus_id,name,driver_version','--format=csv,noheader,nounits'],
        capture_output=True,text=True,timeout=10,check=True)
    rows=list(csv.reader(io.StringIO(response.stdout)))
    if len(rows)!=1 or len(rows[0])!=5:
        raise RuntimeError('One exact physical GPU0 driver witness required')
    index,uuid,pci,name,driver=[v.strip() for v in rows[0]]
    if (index!='0' or not re.fullmatch(r'(?:[0-9A-Fa-f]{4}|[0-9A-Fa-f]{8}):[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7]',pci) or
        not re.fullmatch(r'\d+(?:\.\d+){1,3}',driver) or not name or
        name.casefold() in ('n/a','not supported','[not supported]','unknown','none') or bind(SMI)!=executable):
        raise RuntimeError('GPU witness is incomplete or its query executable changed')
    gpu=dict(index=0,uuid=normalized_uuid(uuid),pci_bus_id=pci.lower(),name=name,
        driver_version=driver,query_executable=executable)
    cpu={}
    for line in Path('/proc/cpuinfo').read_text().splitlines():
        if ':' not in line:continue
        key,value=[part.strip() for part in line.split(':',1)]
        if key in ('vendor_id','cpu family','model','model name','stepping','microcode'):
            cpu.setdefault(key,set()).add(value)
    if not cpu.get('model name') or not cpu.get('vendor_id'):
        raise RuntimeError('Physical CPU policy witness is incomplete')
    result['hardware']=dict(hostname=platform.node(),machine=platform.machine(),
        kernel=platform.release(),cpu={key:sorted(values) for key,values in sorted(cpu.items())},gpu=gpu)
    result['cuda_device_properties']=None
    if spec['gpu']:
        properties=torch.cuda.get_device_properties(0)
        if normalized_uuid(properties.uuid)!=gpu['uuid'] or properties.name!=name:
            raise RuntimeError('The actual CUDA device differs from physical GPU0')
        result['cuda_device_properties']=dict(uuid=gpu['uuid'],name=properties.name,
            major=properties.major,minor=properties.minor,total_memory=properties.total_memory,
            multi_processor_count=properties.multi_processor_count)
    return result
