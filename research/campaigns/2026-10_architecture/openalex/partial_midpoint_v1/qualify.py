"""Resume actual selected placement states and qualify full-input exact restart."""
import gc
import sys
import traceback
from threadpoolctl import threadpool_limits
from partial_core import *
from analysis import totalcap,scalar_cap


def parent_state(d):
    return PARENT_STUDIES[d]/'fits'/f'{d}d'/f'i{STARTS[d]:05d}.npz'


def frame_check(d):
    reference,shift,center,scale,_=frame(d,1)
    prior=read(PARENT/'qualification-first.json')['dimensions'][str(d)]
    assert array_sha(reference)==prior['fixed_reference_sha256']
    np.testing.assert_array_equal(shift,prior['shift'])
    np.testing.assert_array_equal(center,prior['center'])
    assert scale==prior['scale']
    return reference,shift,center,scale


def first():
    started=time.monotonic();deadline=min(DEADLINE,time.time()+1200)
    write(STUDY/'qualification-window.json',{'utc':now(),'deadline_timestamp':deadline,'pid':os.getpid()})
    check_binding(inputs=True)
    matrix=probabilities();records={}
    for d in [2,3]:
        guard(deadline);reference,shift,center,scale=frame_check(d)
        parent=parent_state(d);parent_hash=sha(parent)
        current=read(PARENT_STUDIES[d]/'maps'/key(d,STARTS[d])/'complete.json')
        assert parent_hash==current['partial_state_sha256']
        partial,steps=restore(parent,reference,matrix);assert steps==STARTS[d]
        assert partial.shape==(2005000,d)
        # Reconstruct the complete saved parent map from the actual optimizer state.
        base=np.load(paths(d)['direct300K'],mmap_mode='r')
        stored=np.load(paths(d)['priorPartial'],mmap_mode='r')
        for begin in range(0,len(stored),16384):
            end=min(begin+16384,len(stored));guard(deadline)
            proposal=((np.asarray(partial[begin:end])+shift)/scale+center).astype(np.float32)
            expected,_=totalcap(base[begin:end],proposal)
            np.testing.assert_array_equal(stored[begin:end],expected)
        if d==3:
            evidence=C/'partial-dose-extension-v1'
            oldfirst=read(evidence/'qualification-first.json')['dimensions']['3']
            oldsecond=read(evidence/'qualification-complete.json')['resume_checks']['3']
            assert read(evidence/'qualification-review.json')['status']=='passed'
            assert oldfirst['parent_state_sha256']==parent_hash and oldfirst['parent_steps']==steps
            assert oldfirst['fixed_reference_sha256']==array_sha(reference)
            assert oldsecond['continuous4_vs2_fresh_process2_exact'] and oldsecond['coordinates_gains_and_momentum_all_exact']
            records['3']={**oldfirst,'parent_full_map_replay_exact':True,'inherited_restart_evidence':str(evidence),
                'inherited_first_sha256':sha(evidence/'qualification-first.json'),
                'inherited_second_sha256':sha(evidence/'qualification-complete.json'),
                'new_optimization_updates_run':0}
            del partial,reference,base,stored;gc.collect();continue
        before=time.monotonic();optimize(partial,4);elapsed=time.monotonic()-before
        assert np.isfinite(partial).all() and array_sha(reference)==current['fixed_reference_sha256']
        save_state(STUDY/f'qualification-{d}d-plus4.npz',partial,steps+4)
        del partial
        partial,steps=restore(parent,reference,matrix);optimize(partial,2)
        save_state(STUDY/f'qualification-{d}d-plus2.npz',partial,steps+2)
        assert sha(parent)==parent_hash
        records[str(d)]={'status':'passed','parent_steps':STARTS[d],'rows':2005000,
            'parent_full_map_replay_exact':True,'parent_state_sha256':parent_hash,
            'plus4_sha256':sha(STUDY/f'qualification-{d}d-plus4.npz'),
            'plus2_sha256':sha(STUDY/f'qualification-{d}d-plus2.npz'),
            'fixed_reference_sha256':array_sha(reference),'timed_updates':4,'seconds_four_updates':elapsed,
            'all_qualification_updates_discarded':True}
        write(STUDY/'qualification-progress.json',{'utc':now(),'phase':'first','dimension':d,'records':records})
        del partial,reference,base,stored;gc.collect()
    for fn,h in read(PARENT/'affinities/complete.json')['files'].items():assert sha(PARENT/'affinities'/fn)==h
    write(STUDY/'qualification-first.json',{'status':'passed','utc':now(),'pid':os.getpid(),
        'start_ticks':Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')',1)[1].split()[19],
        'dimensions':records,'seconds':time.monotonic()-started,
        'contract_sha256':sha(STUDY/'contract.json'),'manifest_sha256':sha(CODE/'manifest.json'),
        'quality_scores_computed':False,'final_test_queries_used':False})


def second():
    started=time.monotonic();check_binding();prior=read(STUDY/'qualification-first.json')
    old=Path(f'/proc/{prior["pid"]}/stat')
    assert not old.exists() or old.read_text().rsplit(')',1)[1].split()[19]!=prior['start_ticks']
    deadline=read(STUDY/'qualification-window.json')['deadline_timestamp']
    matrix=probabilities();records={}
    for d in [2,3]:
        guard(deadline);reference,shift,center,scale=frame_check(d)
        rec=prior['dimensions'][str(d)]
        if d==3:
            evidence=Path(rec['inherited_restart_evidence'])
            assert sha(evidence/'qualification-first.json')==rec['inherited_first_sha256']
            assert sha(evidence/'qualification-complete.json')==rec['inherited_second_sha256']
            assert sha(parent_state(d))==rec['parent_state_sha256'] and array_sha(reference)==rec['fixed_reference_sha256']
            records['3']={**read(evidence/'qualification-complete.json')['resume_checks']['3'],
                'inherited_restart_evidence':str(evidence),'new_optimization_updates_run':0}
            del reference;gc.collect();continue
        for n in [2,4]:assert sha(STUDY/f'qualification-{d}d-plus{n}.npz')==rec[f'plus{n}_sha256']
        actual,steps=restore(STUDY/f'qualification-{d}d-plus2.npz',reference,matrix)
        assert steps==STARTS[d]+2;optimize(actual,2)
        expected,steps=restore(STUDY/f'qualification-{d}d-plus4.npz',reference,matrix)
        assert steps==STARTS[d]+4;same(actual,expected)
        assert array_sha(reference)==rec['fixed_reference_sha256'] and sha(parent_state(d))==rec['parent_state_sha256']
        records[str(d)]={'status':'passed','full_rows':2005000,'continuous4_vs2_fresh_process2_exact':True,
            'coordinates_gains_and_momentum_all_exact':True,'parent_and_fixed_reference_unchanged':True}
        write(STUDY/'qualification-progress.json',{'utc':now(),'phase':'second','dimension':d,'records':records})
        del actual,expected,reference;gc.collect()
    raw=sum(prior['dimensions'][str(d)]['seconds_four_updates']/4*(TARGETS[d][-1]-STARTS[d]) for d in [2,3])
    fit_forecast=1.5*raw+600;whole_forecast=fit_forecast+1200+300
    write(STUDY/'qualification-complete.json',{'status':'passed','utc':now(),'pid':os.getpid(),
        'first_receipt_sha256':sha(STUDY/'qualification-first.json'),'resume_checks':records,
        'contract_sha256':sha(STUDY/'contract.json'),'manifest_sha256':sha(CODE/'manifest.json'),
        'raw_additional_update_forecast_seconds':raw,'fit_forecast_with50percent_margin_plus600':fit_forecast,
        'whole_forecast_with1200evaluation_and300wrap':whole_forecast,
        'fits_remaining_window':time.time()+fit_forecast<FIT_DEADLINE and time.time()+whole_forecast<DEADLINE,
        'seconds':time.monotonic()-started,'quality_scores_computed':False,'final_test_queries_used':False})


if __name__=='__main__':
    try:
        with threadpool_limits(limits=4):(first if sys.argv[1]=='first' else second)()
    except BaseException:
        write(STUDY/f'qualification-{sys.argv[1]}-failure.json',{'utc':now(),'traceback':traceback.format_exc()})
        raise
