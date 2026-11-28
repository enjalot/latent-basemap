"""Noise prior/weight schedule indexed by cumulative successful NCE updates."""
import math
LOW=14746/1638

def loss_m(schedule,u):
    assert schedule in ['constant500','loganneal500to9'] and isinstance(u,int) and u>=100000
    if schedule=='constant500' or u<=100000:return 500.
    if u>=150000:return LOW
    return math.exp(math.log(500.)+(u-100000)/50000*(math.log(LOW)-math.log(500.)))

def qualify_schedule():
    rows=[]
    for u in [100000,100001,112500,125000,137500,149999,150000,175000,200000]:
        assert loss_m('constant500',u)==500.
        expected=500.*(LOW/500.)**min((u-100000)/50000,1.)
        value=loss_m('loganneal500to9',u)
        assert math.isclose(value,expected,rel_tol=2e-15,abs_tol=1e-13)
        rows.append({'completed_NCE_updates':u,'m':value})
    assert loss_m('loganneal500to9',100000)==500.
    assert loss_m('loganneal500to9',150000)==LOW
    return rows
