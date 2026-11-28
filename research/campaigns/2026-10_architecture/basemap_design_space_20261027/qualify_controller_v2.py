"""Meaningful resource/dependency safety checks; no GPU or scientific outcomes."""
from .common import *
from . import scheduler as s
from .data_roles import family_prefix
import numpy as np
import tempfile


def main():
    contract=read(ROOT/'campaign.json')
    checks=[]
    with tempfile.TemporaryDirectory(prefix='bds-budget-') as tmp:
        root=Path(tmp)
        (root/'jobs').mkdir();(root/'accounting').mkdir()
        candidate=dict(id='check',threads=1,seconds=10,gpu=True,card='P1',budget_category='screen_initial')
        assert s.portfolio_limit(candidate,contract,root,[]) is None
        checks.append('empty budget admits bounded candidate')
        # Shared costs are counted once globally and one seventh per card.
        write(root/'accounting/shared.json',dict(category='screen_initial',card='shared',cpu_seconds=700,gpu_stage_seconds=70))
        totals=s.expenditure(root)
        assert totals['screen']==[700,70] and totals['P1:screen']==[100,10]
        checks.append('shared charge is once globally and apportioned per card')
        write(root/'accounting/card.json',dict(category='screen_initial',card='P1',cpu_seconds=0,gpu_stage_seconds=1.7*3600-10))
        assert s.portfolio_limit(candidate,contract,root,[])=='portfolio budget: P1:screen_initial'
        checks.append('initial per-card GPU cap enforced with shared cost')
        (root/'accounting/card.json').unlink()
        active=[dict(id='other',spec=dict(id='other',threads=1,seconds=1.7*3600,gpu=True,card='P1',budget_category='screen_initial'))]
        assert s.portfolio_limit(candidate,contract,root,active)=='portfolio budget: P1:screen_initial'
        checks.append('concurrent full reservations count before admission')
        folder=root/'jobs/failed';folder.mkdir()
        fs=dict(id='failed',threads=4,seconds=100,gpu=True,card='P2A',budget_category='screen_diagnostic')
        write(folder/'spec.json',fs)
        write(folder/'receipt.json',dict(id='failed',status='failed',wall_seconds=20,cpu_seconds=1,gpu_stage_seconds=20))
        assert s.expenditure(root)['P2A:screen_diagnostic']==[100,20]
        checks.append('failed attempts retain conservative CPU charge')
        (folder/'receipt.json').unlink()
        write(folder/'state.json',dict(id='failed',status='running',spec=fs))
        assert s.expenditure(root)['P2A:screen_diagnostic']==[600,120]
        checks.append('interrupted unreceipted jobs retain complete reservation')
        write(folder/'state.json',dict(id='failed',status='deferred',spec=fs))
        assert s.expenditure(root)['P2A:screen_diagnostic']==[0,0]
        checks.append('unstarted deferrals do not masquerade as spending')
        write(root/'accounting/total.json',dict(category='followup',card='shared',cpu_seconds=1188*3600,gpu_stage_seconds=0))
        assert s.portfolio_limit(candidate,contract,root,[])=='portfolio budget: all'
        checks.append('closeout CPU reserve protected')
    with tempfile.TemporaryDirectory(prefix='bds-storage-') as tmp:
        root=Path(tmp);cap=contract['resources']
        write(root/'campaign.json',contract)
        assert s.working_disk_cap(root,cap)==19*GIB
        revision=dict(status='registered',campaign=bind(root/'campaign.json'),working_disk_bytes_cap=35*GIB)
        write(root/'registrations/storage-allowance-v1.json',revision)
        assert s.working_disk_cap(root,cap)==35*GIB
        write(root/'registrations/storage-allowance-v1.json',{**revision,'working_disk_bytes_cap':36*GIB})
        try:s.working_disk_cap(root,cap)
        except AssertionError:pass
        else:raise AssertionError('Hard cap bypassed')
        write(root/'registrations/storage-allowance-v1.json',{**revision,'campaign':{'path':'wrong','sha256':'wrong'}})
        try:s.working_disk_cap(root,cap)
        except AssertionError:pass
        else:raise AssertionError('Foreign contract accepted')
        checks.append('Working allowance remains19 without revision; bound35 accepted;36/foreign contract rejected')
    from .jobs import enqueue
    value=read(ROOT/'specs/p1-fit-flat-v1.job.json')
    try:enqueue(value,dependencies=['malformed'])
    except TypeError:pass
    else:raise AssertionError('Malformed dependency admitted')
    checks.append('Malformed queue dependency rejected before mutation')
    labels=np.array([0,1,0,3,4,3,6]);order=np.array([1,0,3,4,2,5,6])
    chosen=family_prefix(order,labels,3)
    assert set(chosen)=={0,1,2,3,5} and len(chosen)>3
    checks.append('pilot selection closes families rather than cutting boundary')
    assert contract['deadline_utc']>contract['new_work_cutoff_utc']>contract['new_fit_cutoff_utc']
    immutable(ROOT/'reports/controller-qualification-v2.json',dict(status='passed',
        experiment_id='BDS-QUAL-02',checks=checks,source=bind(__file__),scheduler=bind(s.__file__),
        scope='Budget/dependency arithmetic and identity-selection fixture; real lease/launch health still checked at each admission.',completed_utc=now()))
    print(json.dumps(dict(status='passed',checks=len(checks))))


if __name__=='__main__':main()
