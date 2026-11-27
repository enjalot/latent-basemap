"""Reuse the qualified 28/40 GiB transition for one OpenAlex optimizer."""
from .common import *
from . import fineweb_umap_middle_phase as original
from .queue_phase_v11 import injected
from .umap_memory_phases import marker_time
from .scheduler import alive
from datetime import timedelta

IDENTIFIER='bench4m-openalex-denseon-U2-n60-admission-v2-time-v3'
POLICY=ROOT/'registrations/openalex-umap-middle-memory-phase-v1.json'
QUAL=ROOT/'reports/openalex-umap-middle-memory-qualification-v1.json'
OUT=ROOT/'reports/openalex-umap-middle-memory-transition-v1.json'


def run():
    q=read(original.QUAL)
    assert q['status']=='passed' and q['source']==bind(original.__file__)
    folder=ROOT/'jobs'/IDENTIFIER;state=read(folder/'state.json')
    assert state['status']=='running' and alive(state['child'])
    marker=marker_time((folder/'stdout.log').read_text());assert marker is not None
    raw=(folder/'resources.jsonl').read_text();lines=raw.splitlines()
    if not raw.endswith('\n'):lines=lines[:-1]
    samples=[json.loads(line) for line in lines];end=datetime.fromisoformat(samples[-1]['utc'])
    recent=[s for s in samples if datetime.fromisoformat(s['utc'])>=end-timedelta(minutes=10)]
    assert len(recent)>=120 and end-datetime.fromisoformat(recent[0]['utc'])>=timedelta(minutes=9)
    assert all(datetime.fromisoformat(s['utc'])>=marker for s in recent)
    maximum=max(s['rss_bytes'] for s in recent)/1024**3;assert 16<maximum<=28
    assert (datetime.now(timezone.utc)-end).total_seconds()<10
    def publish(path,value):
        path=Path(path)
        if path==ROOT/'reports/fineweb-umap-middle-memory-transition-v1.json':path=OUT
        value=dict(value,original_adapter=bind(original.__file__),original_adapter_qualification=bind(original.QUAL),
            transition_function_code_object_unchanged=True,
            preceding_ten_minute_maximum_rss_gib=maximum,observed_cap_headroom_gib=40-maximum)
        if path==POLICY:
            value['reason']=value['reason'].replace('Fineweb','OpenAlex')
            value['scope']='This currently running OpenAlex U2-n60 process only; no future job receives this phase automatically.'
            value['preceding_ten_minute_samples']=recent
        immutable(path,value)
    def report(*values,**kwargs):
        print(*(x.replace('Fineweb','OpenAlex') if isinstance(x,str) else x for x in values),**kwargs)
    function=injected(original.run,IDENTIFIER=IDENTIFIER,POLICY=POLICY,QUAL=QUAL,
        __file__=__file__,immutable=publish,print=report)
    assert function.__code__ is original.run.__code__
    function()


if __name__=='__main__':run()
