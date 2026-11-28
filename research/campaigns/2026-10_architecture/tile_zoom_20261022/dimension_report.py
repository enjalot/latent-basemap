"""Single-condition common-parent dimension contrast, separate from zoom effects."""
from .common import *
from .compare import comparison
from .project import parent_key

def run():
    ds='openalex-denseon';rows=[]
    for n,panels in [(65536,['heldout-65536']),(2000000,['heldout-1000000','projection-8000000','mixed-10000000'])]:
        for panel in panels:rows.append(comparison(ds,n,panel,parent_key(ds,n,3),0,parent_key(ds,n,2),0))
    out=ROOT/'reports/openalex-parent-dimension-contrast-v1.json';assert not out.exists()
    write(out,dict(status='complete',comparisons=rows,
        scope='common-recipe 3D versus 2D parents; one condition and one paired seed; distinct from residual/ghost improvements',completed_utc=now()))

if __name__=='__main__':run()
