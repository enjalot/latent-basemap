"""Complete matched diagnostics for the1M/2M nested projection-reference scales."""
from .common import *
from .stage_benchmarks import job
from .density_shape import output as shape_output


def run():
    rp=ROOT/'registrations/nested-small-reference-diagnostics-v1.json'
    names=[f'reference{m}m-projection-N2-fixed512-cold1000{suffix}-s42'
           for m in [1,2] for suffix in ['', '-fermi-u65536']]
    immutable(rp,dict(status='registered',fits=names,counts=[1000000,2000000],
        existing_large_scales=[4000000,8000000],reference_role='proj_8m',
        source_selection='Exact ordered nested projection-role prefixes;heldout1M is a separate universe.',
        diagnostics=['source-distance excess for all3query methods','tile-restricted six-budget recall,coverage andloading for geometric query insertion',
            'source-only density-v3 epsilon andleave-one-out sensitivity','anchor-pool order sensitivity','radius shape,duplicates andgeometry','boundary-focused direct source-radius audit'],
        change='Add missing1M/2Mprojection-prefix diagnostics to the registered retrieval ladder. Existing fits,queries,source truth,score budgets andforecasts are unchanged.',
        source=bind(Path(__file__)),registered_utc=now()))
    sources=[];densities=[]
    for m in [1,2]:
        n=m*1000000;source=ROOT/'data/density/openalex-denseon'/f'proj_8m-prefix{n}/complete.json';sources.append(str(source))
        job(f'nested-density-source-{m}m',[PYTHON,'-m',MODULE+'.density_source','openalex-denseon','proj_8m',n],
            seconds=2400,threads=8,memory=16,disk=.01,outputs=[source],dependencies=[rp],priority=45)
        for name in [x for x in names if x.startswith(f'reference{m}m-')]:
            fit=ROOT/'fits'/name/'fit.json';dr=ROOT/'registrations/density'/(name+'.json');density=ROOT/'reports/density'/(name+'.json')
            densities.append(str(density))
            job('nested-density-admit-'+name,[PYTHON,'-m',MODULE+'.density_stage',fit,source,dr,density],
                seconds=120,threads=1,memory=2,disk=.01,outputs=[dr],dependencies=[fit,source],priority=46)
            job('nested-density-map-'+name,[PYTHON,'-m',MODULE+'.density_map',dr],seconds=600,threads=4,memory=6,disk=.01,
                outputs=[density],dependencies=[dr],priority=47)
            pool=ROOT/'reports/density-anchor-policy'/(name+'.json')
            job('nested-density-pool-'+name,[PYTHON,'-m',MODULE+'.density_pool_check',density,pool],
                seconds=120,threads=1,memory=2,disk=.01,outputs=[pool],dependencies=[density],priority=48)
            job('nested-density-shape-'+name,[PYTHON,'-m',MODULE+'.density_shape','run',density],
                seconds=600,threads=4,memory=8,disk=.01,outputs=[shape_output(density)],dependencies=[density],priority=49)
            for method in ['micro_source10','queryfermi_source10','querygeometry_source15_r1']:
                score=ROOT/'scores'/name/method/f'projection-{n}/summary.json'
                excess=ROOT/'reports/source-excess'/name/(method+'.json')
                job('nested-excess-'+name+'-'+method,[PYTHON,'-m',MODULE+'.source_excess',score,excess],
                    seconds=300,threads=2,memory=8,disk=.01,outputs=[excess],dependencies=[score],priority=31)
                if method=='querygeometry_source15_r1':
                    tile=ROOT/'tile-scores'/name/method/f'projection-{n}/summary.json'
                    job('nested-tile-'+name,[PYTHON,'-m',MODULE+'.tile_retrieval',score],seconds=600,threads=4,memory=6,disk=.05,
                        outputs=[tile],dependencies=[score],priority=32)
    ext=ROOT/'registrations/density-source-boundary-nested-extension-v1.json'
    base=ROOT/'registrations/density-source-boundary-audit-v1.json';r=read(base)
    immutable(ext,dict(r,source_universes=sources,extension_of=bind(base),
        numerical_core=r['core'],core=bind(Path(__file__).with_name('density_source_audit_extension.py')),
        source=bind(Path(__file__)),registered_utc=now()))
    for path in sources:
        p=Path(path);tag=p.parent.name;out=ROOT/'reports/density-source-audits/openalex-denseon'/(tag+'.json')
        job('nested-density-source-boundary-'+tag,[PYTHON,'-m',MODULE+'.density_source_audit_extension',p],
            seconds=1800,threads=4,memory=6,disk=.01,outputs=[out],dependencies=[p,ext],priority=95,env={'CUDA_VISIBLE_DEVICES':''})
    immutable(ROOT/'registrations/density-shape-nested-extension-v1.json',dict(status='registered',
        density_reports=densities,extension_of=bind(ROOT/'registrations/density-shape-v1.json'),
        source=bind(Path(__file__)),registered_utc=now()))
    print('Nested1M/2Mdensity,tile andsource-excess diagnostics queued',flush=True)


if __name__=='__main__':run()
