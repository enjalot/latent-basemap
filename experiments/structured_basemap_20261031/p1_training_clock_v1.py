"""UNADMITTED PairedFit timing successor; numerical recipe stays inherited.

Adds raw elapsed/exclusive witnesses and fails negative shared intervals.
No CLI or production integration; old clipped histories cannot substitute.
"""
from . import p1_training as original
from .p1_clock_math_v1 import clock_parts,computed_seconds,encoded,seconds


synchronized_time=original.synchronized_time
state_identity=original.state_identity
atomic_torch_save=original.atomic_torch_save


class PairedFit(original.PairedFit):
    def update_clock(self):
        self.attributable_seconds=self.prior_elapsed+synchronized_time(self.device)-self.started
        shared,own=clock_parts(self.attributable_seconds,self.exclusive_arm_seconds)
        previous=getattr(self,'raw_clock',None)
        if previous is not None and (
            seconds(self.attributable_seconds)<seconds(previous['elapsed_seconds']) or
            shared<computed_seconds(previous['shared_seconds']) or
            set(self.exclusive_arm_seconds)!=set(previous['exclusive_arm_seconds']) or
            any(seconds(value)<seconds(previous['exclusive_arm_seconds'][arm]) or
                own[arm]<computed_seconds(previous['exact_arm_pipeline_seconds'][arm])
                for arm,value in self.exclusive_arm_seconds.items())):
            raise ValueError('Nonmonotone clock interval; exclusive work overlaps elapsed time')
        self.raw_clock=dict(semantics='p1-unclipped-paired-clock-v1',elapsed_seconds=self.attributable_seconds,
            exclusive_arm_seconds=dict(self.exclusive_arm_seconds),shared_seconds=encoded(shared),
            exact_arm_pipeline_seconds={arm:encoded(value) for arm,value in own.items()})
        return {arm:float(value) for arm,value in own.items()}

    def grid_record(self):
        value=super().grid_record()
        value['raw_clock']=self.raw_clock
        value['timing_scope']+=' Exact signed decomposition is retained; negative shared intervals fail without clipping.'
        return value

    def run(self,*args,**kwargs):
        if self.stream.successful_updates!=0 or self.attributable_seconds!=0:
            raise ValueError('This clock path requires a fresh producer; continuation needs a separately reviewed successor')
        value=super().run(*args,**kwargs)
        value['final_raw_clock']=self.raw_clock
        value['timing_policy']='p1-unclipped-paired-clock-v1'
        return value

    def restore_into_new_attempt(self,*args,**kwargs):
        raise ValueError('This fresh-producer clock path does not qualify resumed timing histories')
