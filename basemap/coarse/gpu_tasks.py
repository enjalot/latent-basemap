"""GPU entry point, fail-closed until the committed CPU measurement gate."""
from pathlib import Path
import sys,time,os
from .io import read,write,setup,bind,checked

def main():
    spec=read(sys.argv[1]);root=Path(spec['root']);gate=read(root/'gpu-admission.json')
    assert gate['status']=='admitted' and gate['labs_measurement_commit'] and gate['basemap_measurement_commit']
    for key in ['measurement_claims_review','measurement_root_adoption']:checked(gate[key])
    adoption=read(checked(spec['registration_adoption']))
    assert adoption['status']=='adopted'
    for key in ['registration','roster','review']:checked(adoption[key])
    assert Path(adoption['roster']['path']).resolve()==Path(spec['roster']).resolve()
    roster=read(spec['roster']);tick=time.monotonic()
    registered=next(t for t in roster['tasks'] if t['id']==spec['id'])
    assert all(spec[k]==v for k,v in registered.items()),'Task differs from registered recipe'
    infrastructure={'root','roster','module','gpu','registration_adoption','timeout','upper_seconds','depends','requires_files'}
    assert not (set(spec)-set(registered)-infrastructure),'Unregistered task options'
    from basemap.run_controller import GpuLease,check_co_tenants
    with GpuLease(controller_id='coarse-20261109-'+spec['id']) as lease:
        snapshot=check_co_tenants(required_free_gb=29.)
        write(root/'admission-snapshots'/f'{spec["id"]}.json',snapshot)
        setup(True)
        from . import training,projection,relations,existing
        projection.CHILD_PASS_FDS=lease.pass_fds()
        os.environ['BASEMAP_GPU_LEASE_FD']=str(lease.fileno())
        os.environ['BASEMAP_GPU_LEASE_TOKEN']=lease.token
        module=existing if spec['operation']=='source_realization' else relations if spec['operation']=='prepare_query_pairs' else training if spec['operation'] in ['fit','prepare_pairs'] else projection
        getattr(module,spec['operation'])(root,roster,spec)
    write(root/'results'/f'{spec["id"]}.json',dict(status='complete',wall_seconds=time.monotonic()-tick,spec=spec,source=bind(__file__)))
if __name__=='__main__':main()
