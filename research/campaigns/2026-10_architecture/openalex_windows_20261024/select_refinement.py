"""Freeze the adaptive-parent choice before running child fits."""
from .common import *
from .readout import load_score,compare
import numpy as np


def run():
    groups=np.load(ROOT/'data/legacy255k/query_families.i64.npy');_,base,_=load_score('oa-2000000-N2-common-v3')
    candidates=[]
    for engine in ['umap60','tsne15_heavy']:
        name=f'oa-2000000-N2-common-v3-adaptive256-{engine}-s42';s,a,b=load_score(name)
        c=compare(a,base,groups);valid=c['B15_positive_lower'] and c['B250_retained'] and c['B2000_retained']
        candidates.append(dict(name=name,score=b,comparison_to_parent=c,eligible=valid,B15=float(a[:,0].mean()),engine=engine))
    valid=[c for c in candidates if c['eligible']]
    chosen=max(valid or candidates,key=lambda c:c['B15'])
    immutable(ROOT/'registrations/round2-refinement-selection-v1.json',dict(status='registered',created_utc=now(),
        candidates=candidates,parent_name=chosen['name'],engine=chosen['engine'],parent_passes_broad_retention=chosen['eligible'],
        selection_rule='Highest full-panel B15 among positive-tight and B250/B2000 retaining adaptive parents; if none, highest B15 mechanism-only parent with failure labeled.',
        leaf_budgets=[64,128],policies=['occupancy','error'],depth_per_parent_max=3,
        minimum_child_global_source15_coverage=.65,minimum_parent_internal_edge_retention=.90,
        minimum_child_rows=256,minimum_split_balance=.2,
        refitting='Only newly split children are fitted; unsplit parent coordinates are reused bitwise.',
        source=bind(Path(__file__)),round_registration=bind(ROOT/'registrations/round2-v1.json')))
    print('adaptive parent selected',chosen['name'],'retaining',chosen['eligible'],flush=True)


if __name__=='__main__':run()
