"""Source-anchor insertion effects, separate from coordinate training effects."""
from .common import *
from .compare import comparison
from .project import parent_key

def run():
    parent=[];learning=[];cost=[]
    for ds in ('openalex-denseon','monet-dino-pca768'):
        for arm in ('tile_only','ghost'):
            key=f'{ds}-65536-N2-insertion_{arm}-s42';p=ROOT/'fits'/key/'fit_receipt.json';f=read(p)
            assert f['actual_updates']==0 and f['training_coordinates_reused']
            cost.append(dict(fit=bind(p),insertion=f['insertion'],containment=f['containment'],batch_independence=f['insertion_batch_independence']))
            for z in (2,3):
                parent.append(comparison(ds,65536,'heldout-65536',key,z,parent_key(ds,65536),0))
                learning.append(comparison(ds,65536,'heldout-65536',f'{ds}-65536-N2-teacher_{arm}-s42',z,key,z))
    write(ROOT/'reports/coordinate-insertion-control-readout-v1.json',dict(status='complete',
        parent_comparisons=parent,coordinate_learning_comparisons=learning,cost_and_qualification=cost,
        scope='Post-screen development diagnostic; same anchors/insertion and owners, with or without coordinate training. This does not turn insertion into neural-forward inference.',
        registration=bind(ROOT/'registrations/coordinate-insertion-control-v1.json'),completed_utc=now()))

if __name__=='__main__':run()
