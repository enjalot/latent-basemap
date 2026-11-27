"""R18: neighborhood hyperedges compared with the fixed four-family union."""
from .common import *
from . import hypergraph_windows_core as core
from . import diffusion_window_probe as original
from . import adaptive_reference as task_core
from .stage_benchmarks import job
from types import FunctionType
import ast
import inspect
import sys


REG=ROOT/'registrations/round18-hypergraph-window-portfolio-v1.json'
QUAL=ROOT/'reports/hypergraph-windows-qualification-v1.json'
ADAPTER=ROOT/'reports/hypergraph-window-probe-adapter-qualification-v1.json'
OUT=ROOT/'reports/round18-hypergraph-window-probe-v1.json'


def worker(args):
    function=FunctionType(task_core.task.__code__,dict(task_core.task.__globals__,proposals=core.proposals))
    assert function.__code__ is task_core.task.__code__
    return function(args)


def publish(path,value):
    if Path(path)==OUT:
        controls=[row for row in value['records'] if row['mode']=='extended']
        candidates=[row for row in value['records'] if row['mode']=='hyperstar']
        assert len(controls)==len(candidates)==3
        prior=read(original.OUT)
        for row in controls:
            previous=next(r for r in prior['records'] if r['mode']==row['mode'] and r['arm']==row['arm'])
            assert row==previous
        value=dict(value,records=candidates,replayed_control_records=controls,
            four_family_control_replayed_bitwise=True,control_evidence=bind(original.OUT))
    immutable(path,value)


def adapted():
    tree=ast.parse(inspect.getsource(original.run));changes=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and isinstance(node.value,str):
            before=node.value
            after=before.replace('diffusion','hyperstar').replace('DIFFUSION','HYPERGRAPH').replace('Diffusion','Hypergraph')
            if after!=before:node.value=after;changes.append(dict(before=before,after=after))
    assert changes
    namespace=dict(original.__dict__,REG=REG,QUAL=QUAL,OUT=OUT,core=core,worker=worker,
        immutable=publish,__file__=__file__)
    exec(compile(ast.fix_missing_locations(tree),__file__,'exec'),namespace)
    return namespace['run'],changes


def stage():
    q=read(QUAL);assert q['status']=='passed' and q['core']==bind(core.__file__)
    for binding in q['core_dependencies']:assert bind(binding['path'])==binding
    for relative,digest in q['vendor'].items():assert sha(Path(q['vendor_path'])/relative)==digest
    old=read(original.REG);evidence=read(original.OUT)
    assert evidence['status']=='complete' and evidence['registration']==bind(original.REG)
    assert not any(r['proxy_admission_passed'] for r in evidence['records'] if r['mode']=='diffusion')
    fn,changes=adapted()
    immutable(ADAPTER,dict(status='passed',source=bind(Path(__file__)),original=bind(original.__file__),
        original_hierarchy_task=bind(task_core.__file__),core_qualification=bind(QUAL),
        only_family_label_and_message_literals_changed=changes,
        allocation_arithmetic_and_root_replay_unchanged=True,
        output_only_moves_identical_extended_rows_to_control_records=True,completed_utc=now()))
    reg=dict(old,round=18,source=bind(Path(__file__)),qualification=bind(QUAL),adapter=bind(ADAPTER),
        predecessor_evidence=[bind(original.OUT),bind(original.REG)],
        work=str(ROOT/'data/hypergraph-window-proposals/reference1m-v1'),
        modes=['hyperstar'],new_query_admission_modes=['hyperstar'],
        split_rule={k:v for k,v in old['split_rule'].items() if not k.startswith('diffusion')},
        question='Do source-neighborhood group penalties add useful splits beyond the four-family window union?',
        motivation='Triangle and flow add complementary source candidates; R17 combines them successfully. Diffusion adds too little beyond that control. Star expansion changes what a source-neighborhood split costs rather than searching more modes of the same pairwise graph.',
        source_policy='Compare the added hyperstar family only against the fixed four-family union at each identical positive recall-loss budget. Require at least1% additional source-weighted loading reduction. Replaying the existing union does not admit it as another new arm. Zero-budget row is diagnostic.',
        query_policy='Every source-passing hyperstar arm receives allthree fixed independent predictors. Geometry isprimary. Compare against fixedparent,originalR7 andsame-budget R17four-familycontrol. Preserve allsix recall/FFR budgets,tile coverage/loading,source-distance excess,density,shape,correctedfog,broad geometry,purity andcost.',
        matching_control_registration=bind(ROOT/'registrations/round17-diffusion-window-evaluation-v1.json'),
        transfer='Every1M query-passing hyperstar policy transfers to4M projection references regardless of its new source-only proxy, with allcontrols andsame budget,depth,seed policy andmetrics. Noautomatic8M extension.',
        unusual_idea=dict(name='Source-neighborhood hypergraph star expansion',
            sources=['https://arxiv.org/abs/2001.02817','https://papers.karypis.org/glaros/files/sw/metis/manual.pdf'],
            literature='Hyperedge splitting functions distinguish different divisions of a group; star andclique graph expansions are common reductions. METIS allows nonnegative vertex population weights.',
            adaptation='Each reference center plus its source15 is a16-member hyperedge. A zero-population auxiliary hub connects toall16members withunit edges. BalancedMETIS counts only originalreferences; the unchanged childretention gates andbest-basis allocator decide eligibility.',
            objective='After optimal independent hub assignment, each hyperedge costs min(left_members,right_members). The rawMETIScut and independently minimizedhubcost are both retained.',
            limitation='This is not anall-or-nothing hyperedgecut, the cited exacts-t solver, or a globally optimal balanced hypergraph partition. Each sourceprobe testsone fixed heuristic recipe.'),
        resource_policy='OneCPU-only600-second sourceprobe,fourthreads,4GiB,.3GiBdisk. Noquery outcomes select proposals; allcampaign limits remain.',
        registered_utc=now())
    from experiments.openalex_windows_20261024 import joint_adaptive_core,atlas_partition_v2
    reg['worker_dependencies']=[*old['worker_dependencies'],bind(joint_adaptive_core.__file__),bind(atlas_partition_v2.__file__)]
    immutable(REG,reg)
    job('r18-hypergraph-window-probe',[PYTHON,'-m',MODULE+'.hypergraph_window_probe','run'],fit=True,
        seconds=600,threads=4,memory=4,disk=.3,outputs=[OUT],dependencies=[REG,QUAL,ADAPTER],priority=54)
    print('R18 hypergraph screen registered against the frozen four-family control')


def run():
    proof=read(ADAPTER);assert proof['status']=='passed' and proof['source']==bind(Path(__file__))
    assert proof['original']==bind(original.__file__) and proof['core_qualification']==bind(QUAL)
    q=read(QUAL)
    for relative,digest in q['vendor'].items():assert sha(Path(q['vendor_path'])/relative)==digest
    adapted()[0]()


if __name__=='__main__':{'stage':stage,'run':run}[sys.argv[1]]()
