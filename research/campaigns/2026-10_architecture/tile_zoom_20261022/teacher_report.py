"""Keep free-coordinate headroom and insertion evidence separate from neural claims."""
from .common import *
from .compare import comparison
from .project import parent_key

def run():
    rows=[];contrasts=[];cost=[]
    for ds in ('openalex-denseon','monet-dino-pca768'):
        for arm in ('unconstrained','tile_only','ghost'):
            key=f'{ds}-65536-N2-teacher_{arm}-s42';fit=read(ROOT/'fits'/key/'fit_receipt.json')
            cost.append(dict(key=key,fit_seconds=fit['fit_seconds'],insertion=fit['insertion'],
                containment=fit['containment'],batch_independence=fit['insertion_batch_independence']))
            for z in (2,3):
                rows.append(comparison(ds,65536,'heldout-65536',key,z,parent_key(ds,65536),0))
                contrasts.append(comparison(ds,65536,'heldout-65536',key,z,f'{ds}-65536-N2-{arm}-s42',z))
        for arm in ('tile_only','unconstrained'):
            for z in (2,3):contrasts.append(comparison(ds,65536,'heldout-65536',f'{ds}-65536-N2-teacher_ghost-s42',z,f'{ds}-65536-N2-teacher_{arm}-s42',z))
    out=ROOT/'reports/coordinate-teacher-readout-v1.json';assert not out.exists()
    write(out,dict(status='complete',parent_comparisons=rows,mechanism_comparisons=contrasts,cost_and_qualification=cost,
        scope='diagnostic optimized coordinates with frozen-training insertion; neither neural forward inference nor a 2M claim',
        completed_utc=now(),registration=bind(ROOT/'registrations/coordinate-teacher-v1.json')))
    print('coordinate teacher readout complete')

if __name__=='__main__':run()
