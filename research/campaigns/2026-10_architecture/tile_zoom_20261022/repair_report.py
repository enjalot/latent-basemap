"""The one feature-reuse repair, retaining every registered comparison."""
from .common import *
from .compare import comparison
from .project import parent_key

def main():
    n=65536;panel='heldout-65536';rows=[];extra=[]
    for dataset in ('openalex-denseon','monet-dino-pca768'):
        parent=parent_key(dataset,n)
        for arm in ('reuse_unconstrained','reuse_tile_only','reuse_ghost','reuse_static_fine','reuse_unconditioned'):
            for level in ([3] if arm=='reuse_static_fine' else [2,3]):
                key=f'{dataset}-{n}-N2-{arm}-s42'
                row=comparison(dataset,n,panel,key,level,parent,0)
                b15=row['budgets']['B15'];b250=row['budgets']['B250'];b2k=row['budgets']['B2000']
                row['small_screen_vs_parent']=bool(((b15['difference']>=.005 and b15['ci95'][0]>0) or
                    (b250['difference']>=.01 and b250['ci95'][0]>0)) and b2k['difference']>=-.03)
                rows.append(row)
        for control,levels in [('reuse_tile_only',[2,3]),('reuse_unconstrained',[2,3]),
            ('reuse_unconditioned',[2,3]),('reuse_static_fine',[3]),('ghost',[2,3]),('flat',[2,3])]:
            for level in levels:
                extra.append(comparison(dataset,n,panel,f'{dataset}-{n}-N2-reuse_ghost-s42',level,
                    f'{dataset}-{n}-N2-{control}-s42',0 if control=='flat' else level))
    write(ROOT/'reports/small65k-feature-reuse-readout-v1.json',dict(status='complete',parent_comparisons=rows,
        mechanism_comparisons=extra,repair_registration=bind(ROOT/'registrations/feature-reuse-repair-v1.json'),
        completed_utc=now(),role='exposed development',screen_families=1024,additional_repairs_permitted=0))
    for r in rows:
        print(r['dataset'],r['candidate_key'],r['candidate_level'],
            [round(r['budgets'][b]['difference']*100,3) for b in ('B15','B250','B2000')],r['small_screen_vs_parent'])

if __name__=='__main__':main()
