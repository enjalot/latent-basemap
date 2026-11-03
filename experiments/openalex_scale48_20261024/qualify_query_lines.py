"""Compare line sweep proposals with exhaustive bisector-interval enumeration."""
from .common import *
from .query_lines_core import line_candidates,improve
from experiments.openalex_windows_20261024.query_geometry_core import full_scores
import numpy as np


def run():
    rng=np.random.default_rng(819);checked=[]
    for case in range(24):
        points=rng.normal(size=(64+case,2));positive=points[rng.choice(len(points),15,replace=False)]
        if case%4==0:
            points[:4]=points[4];positive=points[:15]
        origin=rng.normal(size=2)*.1;angle=case*np.pi/13;direction=np.array([np.cos(angle),np.sin(angle)])
        proposed,predicted=line_candidates(points,positive,origin,direction,-1.,1.,limit=10000)
        direct=full_scores(points,proposed,positive)
        np.testing.assert_allclose(predicted,direct,atol=2e-14,rtol=0)
        # Independent all-pairs construction includes even negative/negative
        # events, and scores every resulting open interval by full sorting.
        delta=points-origin;c=(delta*delta).sum(axis=1);b=-2*(delta@direction)
        a,j=np.triu_indices(len(points),1);valid=b[a]!=b[j]
        events=(c[j[valid]]-c[a[valid]])/(b[a[valid]]-b[j[valid]])
        boundaries=np.unique(np.r_[-1.,events[(events>-1)&(events<1)],1.])
        mids=boundaries[:-1]+.5*np.diff(boundaries);oracle=full_scores(points,origin+mids[:,None]*direction,positive)
        np.testing.assert_allclose(direct.max(),oracle.max(),atol=2e-14,rtol=0)
        stages,values,count=improve(points,positive,origin,origin,1.,origin-2,origin+2)
        again=improve(points,positive,origin.copy(),origin.copy(),1.,origin-2,origin+2)
        np.testing.assert_array_equal(stages,again[0]);np.testing.assert_array_equal(values,again[1])
        checked.append(dict(case=case,references=len(points),duplicate_fixture=case%4==0,
            all_pair_intervals=len(mids),proposed_intervals=len(proposed),best=float(direct.max()),request_replay_bitwise=True))
    write(ROOT/'reports/query-lines-qualification-v1.json',dict(status='passed',checks=checked,
        core=bind(REPO/'experiments/openalex_scale48_20261024/query_lines_core.py'),
        scorer=bind(REPO/'experiments/openalex_windows_20261024/query_geometry_core.py'),
        scope='Exact dense score equals predicted open-interval credit,including permanent duplicate ties;max matches exhaustive all-pairs line arrangement. Independent repeat,trust cap,tile bounds and monotone dense-checked acceptance.',
        source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':run()
