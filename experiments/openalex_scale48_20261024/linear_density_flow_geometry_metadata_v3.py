"""Use the qualified R32 in-memory method-list repair for geometry placements."""
from .common import *
from . import linear_density_flow_query_metadata_v2 as metadata
from . import reference_geometry as original
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import sys

QUAL=ROOT/'reports/linear-density-flow-geometry-metadata-qualification-v3.json'
REG=ROOT/'registrations/linear-density-flow-geometry-metadata-admission-v3.json'


def adapted(name):
    context=injected(metadata.queries.context,read=metadata.reader(name))
    def publish(path,value):
        metadata.publish(path,dict(value,geometry_metadata_adapter=bind(Path(__file__)),
            geometry_metadata_qualification=bind(QUAL),geometry_metadata_admission=bind(REG)))
    return injected(original.run,context=context,write=publish)


def run(name):
    metadata.validate();q=read(QUAL)
    assert q['source']==bind(Path(__file__)) and q['original']==bind(original.__file__)
    assert q['metadata']==bind(metadata.__file__) and read(REG)['qualification']==bind(QUAL)
    function=adapted(name);assert function.__code__ is original.run.__code__;function(name)


def successor(name,submit=job):
    identifier='matched-'+name+'-query-geometry';item=read(ROOT/'queue'/(identifier+'.json'));spec=read(item['job']['path'])
    assert spec['argv']==[PYTHON,'-m',MODULE+'.reference_geometry',name]
    submit(identifier+'-metadata-v3',[PYTHON,'-m',MODULE+'.linear_density_flow_geometry_metadata_v3','run',name],
        seconds=spec['seconds'],threads=spec['threads'],memory=spec['memory_gib'],disk=spec['disk_gib'],
        outputs=spec['expected_outputs'],dependencies=[*item['dependencies'],QUAL,REG],priority=item['priority'],env=spec['env'])


def qualify():
    metadata.validate();cases=[];captured=[]
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,
            seconds=kwargs['seconds'],threads=kwargs['threads'],memory_gib=kwargs['memory'],
            disk_gib=kwargs['disk'],expected_outputs=list(map(str,kwargs['outputs'])),env=kwargs['env'])
        validate_job(spec,read(ROOT/'campaign.json'));captured.append(spec)
    for name in metadata.experiment.NAMES.values():
        identifier='matched-'+name+'-query-geometry';spec=read(ROOT/'specs'/(identifier+'.job.json'))
        assert not (ROOT/'jobs'/identifier/'state.json').exists()
        assert all(not Path(p).exists() for p in spec['expected_outputs'])
        function=adapted(name);assert function.__code__ is original.run.__code__
        assert all(function.__globals__[k] is v for k,v in original.run.__globals__.items() if k not in ['context','write'])
        actual=function.__globals__['context'](name)
        assert 'querygeometry_source15_r1' in actual[1]['query_methods']
        assert actual[1]==metadata.reader(name)(metadata.experiment.MASTER)
        successor(name,submit=capture)
        for key in ['seconds','threads','memory_gib','disk_gib','expected_outputs','env','gpu','is_fit']:
            assert captured[-1][key]==spec[key]
        cases.append(dict(name=name,fit=bind(actual[2]),original_job=bind(ROOT/'specs'/(identifier+'.job.json'))))
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),original=bind(original.__file__),
        metadata=bind(metadata.__file__),metadata_qualification=bind(metadata.QUAL),cases=cases,
        geometry_code_object_and_all_numerical_globals_unchanged=True,
        only_context_read_and_provenance_write_adapted=True,
        two_valid_same_output_resource_successors=True,new_query_coordinates_or_truth_not_opened=True,completed_utc=now()))
    print('R32 geometry metadata adapter qualified for both unstarted geometry placements.',flush=True)


def admit():
    q=read(QUAL);assert q['source']==bind(Path(__file__)) and q['status']=='passed'
    immutable(REG,dict(status='admitted',source=bind(Path(__file__)),qualification=bind(QUAL),
        original_metadata_admission=bind(metadata.REG),
        correction='Apply the already qualified in-memory query-method list to the unchanged geometry placement context.',registered_utc=now()))
    for c in q['cases']:
        identifier='matched-'+c['name']+'-query-geometry'
        immutable(ROOT/'queue-cancelled'/(identifier+'.json'),dict(successor=identifier+'-metadata-v3',
            admission=bind(REG),reason='The geometry routine also validates the inherited registration method list.',cancelled_utc=now()))
        successor(c['name'])
    print('Two unstarted R32 geometry placements now use the qualified metadata context.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
