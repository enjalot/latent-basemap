"""Result-driven transfer gate for the capacity-matched graph atlas."""
from .common import *
from .readout import load_score,compare
import numpy as np


def run():
    name='oa-2000000-N2-common-v3-metis32-s42-tsne15_heavy-s42'
    parent='oa-2000000-N2-common-v3-adaptive256-tsne15_heavy-s42'
    s,a,ab=load_score(name);_,b,bb=load_score(parent)
    groups=np.load(ROOT/'data/legacy255k/query_families.i64.npy');delta=compare(a,b,groups)
    selected=delta['B15_positive_lower'] and delta['B250_retained'] and delta['B2000_retained']
    report=dict(status='complete',selected=selected,candidate=ab,control=bb,comparison=delta,
        rule='positive B15 paired lower95%; B250 lower>=-2pp; B2000 lower>=-3pp versus current strong adaptive parent',
        transfer='32 leaves on255K to256 leaves on2M keeps roughly8K fitted points per owner; no claim that reference densities match',
        source=bind(Path(__file__)),completed_utc=now())
    write(ROOT/'reports/round4-scale-selection-v1.json',report)
    if selected:immutable(ROOT/'registrations/round4-scale-selection-v1.json',report)
    print('ATLAS SCALE SELECTION',selected,delta,flush=True)


if __name__=='__main__':run()
