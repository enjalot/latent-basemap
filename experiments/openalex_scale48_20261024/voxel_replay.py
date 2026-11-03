from .common import *
import numpy as np


def run():
    reg=read(ROOT/'registrations/voxel8m-followup-v1.json');records=[]
    for name in reg['teachers']:
        method='world_bce256_f32' if 'trustfermi' in name else 'world_bce256'
        old=WINDOW/'placements'/name/method/'dev_queries.00000000-4096.json'
        new=ROOT/'placements'/name/'world_bce256_f32/dev_queries.00000000-4096.json'
        a,b=read(old),read(new)
        assert a['bitwise_independent_requests'] and b['bitwise_independent_requests']
        assert a['fit']==b['fit']==reg['fits'][name]
        assert a['anchors']==b['anchors']
        for x in [a,b]:assert bind(x['coordinates']['path'])==x['coordinates']
        np.testing.assert_array_equal(np.load(a['coordinates']['path']),np.load(b['coordinates']['path']))
        records.append(dict(old=bind(old),new=bind(new),coordinates_bitwise_identical=True))
    write(ROOT/'reports/voxel-insertion-replay-v1.json',dict(status='passed',records=records,
        source=bind(Path(__file__).with_name('voxel_insert.py')),review_source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':run()
