"""Freeze the joint research comparison and cost evidence before fresh outcomes.

This is a metadata-only constructor. It never reads reserved query arrays.
The qualified production opening gates still check the completed design.
"""
import argparse
import copy
import csv
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from common import H, read, sha, now
from fresh_validation_math import key, REGISTRY_SHA
from fresh_final_assessment import CODE, validate_design

MAIN = 'final-fresh-main-intent-v1.json'
WIDE = 'final-fresh-wide-intent-v1.json'
RETAINED = 'final-fresh-retained-intent-v1.json'
ASSESSMENT = 'final-fresh-assessment-v1.json'
CONTRACT = 'final-fresh-opening-contract-v1.json'
COSTS = 'final-fresh-lifecycle-evidence-v1.json'
CORE = {'monet-clip512', 'monet-dino1536', 'openalex', 'jina-fineweb'}
BASE = ['large_flat263long', 'large_flat413long', 'backbone_fine15', 'backbone_blend_local50']
SCALE = ['large800', 'million200']
SEED = 202610195800
NREF = {'main':262144, 'wide':1048576, 'retained':217782}
SCOPE = ('Conditional on these fixed fits and reference populations; query families are the resampling unit. '
    'No simultaneous campaign-wide guarantee, seed or corpus-population resampling. Eight representations '
    'are five corpus families; paired MONET and paired FineWeb representations are not independent corpora. '
    'The hierarchy is a multiview policy, not a single nested static map or continuous zoom. Broad intervals '
    'crossing zero do not establish noninferiority. No full-corpus125M or103M quality claim. Source truth '
    'changes with reference population. Unknown lifecycle phases remain unknown; no automatic promotion.')


def freeze(path, value):
    import json
    assert not path.exists(), str(path)
    with path.open('x') as f: json.dump(value, f, indent=2); f.write('\n')
    path.chmod(0o444)


class Evidence:
    def __init__(self): self.bindings = {}
    def bind(self, path, expected=None):
        path = Path(path)
        assert not ('validation-query-roles-v1' in path.parts and path.name.endswith('.npy'))
        digest = sha(path)
        if expected is not None: assert digest == expected, str(path)
        if str(path) in self.bindings: assert self.bindings[str(path)] == digest
        self.bindings[str(path)] = digest
        return digest
    def descriptor(self, path): return {'path':str(path), 'sha256':self.bind(path)}
    def stage(self, name):
        root = H/name; t = read(root/'terminal.json')
        assert t['status'] == 'complete' and t['returncode'] == 0 and t['worker_exited']
        self.bind(root/'terminal.json'); self.bind(root/'summary.json', t['summary_sha256'])
        return {'path':str(root), 'summary_sha256':t['summary_sha256']}
    def receipt(self, path):
        self.bind(path); value=read(path); assert value['status']=='complete'; return value
    def csv(self, stage, filename, name, d, arm):
        self.stage(stage); path=H/stage/filename; self.bind(path)
        rows=list(csv.DictReader(path.open()))
        selected=[r for r in rows if r['representation']==name and int(r['dimension'])==d and r.get('arm',r.get('policy'))==arm]
        assert len(selected)==1
        return selected[0], {'artifact':self.descriptor(path),'where':{'representation':name,'dimension':d,
                ('arm' if 'arm' in selected[0] else 'policy'):arm}}


def number(value): return None if value in [None, ''] else float(value)


def cost_record(e, kind, recipe):
    name,d,label=recipe['name'],recipe['dimension'],recipe['label']; case=f'{name}-{d}d'
    nref=NREF[kind]; retained=label=='retained_incumbent'; scale=label in SCALE
    blend=label=='backbone_blend_local50'; fine=label=='backbone_fine15'
    if retained:
        rows=list(csv.DictReader((H/'policy-costs-retained-v1/costs.csv').open()))
        arm=next(r['policy'] for r in rows if int(r['dimension'])==d and r['representation']==name)
        row,origin=e.csv('policy-costs-retained-v1','costs.csv',name,d,arm)
        mapping={'fit_row_epochs':'training_row_epochs','fit_calls':'fit_nodes_counted_once',
            'fit_call_seconds':'fit_seconds','CSR_schedule_checks':'CSR_schedule_checks',
            'support_coordinate_bytes':'support_coordinate_bytes_if_identified','query_placement_passes':'query_placement_passes'}
    elif scale:
        row,origin=e.csv('million-support-report-v2','support-scale-costs.csv',name,d,label)
        mapping={'fit_row_epochs':'row_epochs','fit_calls':'intrinsic_fit_calls',
            'fit_call_seconds':'observed_intrinsic_fit_seconds','CSR_schedule_checks':'CSR_schedule_checks',
            'support_coordinate_bytes':'support_coordinate_bytes','graph_seconds_isolated':'observed_graph_construction_seconds_isolated'}
    else:
        arm={'large_flat263long':'flat263_long','large_flat413long':'flat413_long',
             'backbone_fine15':'backbone_fine15','backbone_blend_local50':'local_fraction0.5'}[label]
        stage=('backbone-wide-blend-report-v1' if blend else 'hierarchy-wide-extension-report-v1') if kind=='wide' else (
              'backbone-static-blend-report-v1' if blend else 'backbone-hierarchy-report-v1')
        row,origin=e.csv(stage,'recipe-costs.csv',name,d,arm)
        mapping={'fit_row_epochs':'training_row_epochs','fit_calls':'fit_nodes_counted_once',
            'fit_call_seconds':'sum_recorded_fit_call_seconds','CSR_schedule_checks':'CSR_schedule_checks',
            'support_coordinate_bytes':'support_coordinate_bytes','query_placement_passes':'query_placement_passes'}
    values={k:number(row.get(v)) for k,v in mapping.items()}
    derivations={k:({'operation':'csv_cell',**origin,'column':v} if v in row else
        {'operation':'unknown','reason':'This exact historical ledger does not identify '+v+'.'}) for k,v in mapping.items()}
    artifacts=[origin['artifact']]
    def observed(metric,path,keys):
        r=e.receipt(path); value=r
        for k in keys:value=value[k]
        values[metric]=number(value);derivations[metric]={'operation':'json_number','artifact':e.descriptor(path),'keys':keys}
        artifacts.append(e.descriptor(path))
    def constant(metric,value,formula):
        values[metric]=value;derivations[metric]={'operation':'declared_recipe_arithmetic','formula':formula,'name':name,'dimension':d,'references':nref,'label':label}
    if scale: constant('query_placement_passes',1,'One static map placement against the frozen support.')
    constant('reference_coordinate_route_bytes',nref*(2*d*4+1 if fine else d*4),
        'reference_rows * (2*dimension*4 + one route byte) for the hierarchy; reference_rows*dimension*4 otherwise. FP32 coordinates; excludes IDs, indexes, embeddings and metadata.')
    values['preprocessing_seconds_isolated']=None
    derivations['preprocessing_seconds_isolated']={'operation':'unknown','reason':'Historical stages combine role construction, normalization, source search, PCA or qualification; no isolated preprocessing timer.'}
    values.setdefault('graph_seconds_isolated',None)
    derivations.setdefault('graph_seconds_isolated',{'operation':'unknown','reason':'No isolated graph construction timer identified for this exact recipe.'})
    if retained:
        values['reference_projection_call_seconds']=None
        derivations['reference_projection_call_seconds']={'operation':'unknown','reason':'Retained engine historical full reference projection not isolated; incremental query evaluation is not its lifecycle cost.'}
        artifacts += [e.descriptor(H/'policy-costs-retained-v1'/case/'complete.json'), e.descriptor(H/'fresh-incumbent-catalog-v1/catalog.json')]
    else:
        observed('shared_original_source_component_seconds',H/'large-source-search-v1'/name/'complete.json',['seconds'])
        # Geometry-cohort preparation is shared across every comparison, not allocated to a recipe.
        observed('shared_geometry_source_component_seconds',H/'source-search-v1'/name/'complete.json',['seconds'])
        if label=='million200':
            observed('shared_million_preparation_component_seconds',H/'million-support-source-v2'/name/'complete.json',['seconds'])
        if fine or blend:
            observed('shared_local_source_component_seconds',H/'backbone-hierarchy-source-v1'/case/'complete.json',['seconds'])
            observed('shared_partition_preparation_component_seconds',H/'backbone-hierarchy-parents-v1'/case/'complete.json',['seconds'])
        if kind=='wide':
            observed('shared_wide_source_component_seconds',H/'wide-source-v2'/name/'complete.json',['seconds'])
        if scale:
            if label=='large800' and kind!='wide':
                observed('reference_projection_call_seconds',H/'support-dose-factorial-evaluation-v1'/case/'complete.json',['cells','large800','projection_seconds'])
            else:
                values['reference_projection_call_seconds']=number(row['observed_intrinsic_full_projection_seconds'])
                derivations['reference_projection_call_seconds']={'operation':'csv_cell',**origin,'column':'observed_intrinsic_full_projection_seconds'}
        elif kind=='wide':
            fields=['original_global_projection_seconds','additional_global_projection_seconds','original_fine_projection_seconds','additional_fine_projection_seconds']
            values['reference_projection_call_seconds']=math.fsum(number(row[f]) for f in fields)
            derivations['reference_projection_call_seconds']={'operation':'sum_csv_cells',**origin,'columns':fields}
        elif blend:
            values['reference_projection_call_seconds']=number(row['observed_panel_projection_call_seconds'])
            derivations['reference_projection_call_seconds']={'operation':'csv_cell',**origin,'column':'observed_panel_projection_call_seconds'}
        elif fine:
            p=H/'large-evaluation-v1'/case/'complete.json';q=H/'backbone-hierarchy-evaluation-v1'/case/'complete.json'
            sources=[(p,['maps','flat263-long','projection_seconds']),(q,['fine_projection_seconds'])]
            parts=[]
            for path,keys in sources:
                v=e.receipt(path)
                for k in keys:v=v[k]
                parts.append({'artifact':e.descriptor(path),'keys':keys,'value':v});artifacts.append(e.descriptor(path))
            values['reference_projection_call_seconds']=math.fsum(x['value'] for x in parts)
            derivations['reference_projection_call_seconds']={'operation':'sum_json_numbers','terms':parts}
        elif label=='large_flat263long':
            observed('reference_projection_call_seconds',H/'large-evaluation-v1'/case/'complete.json',['maps','flat263-long','projection_seconds'])
        else:
            observed('reference_projection_call_seconds',H/'backbone-hierarchy-evaluation-v1'/case/'complete.json',['flat_projection_seconds'])
    assert set(values)==set(derivations)
    for value in values.values(): assert value is None or (math.isfinite(value) and value>=0)
    observations={}
    if retained:
        historical=e.receipt(H/'policy-costs-retained-v1'/case/'complete.json')
        observations=historical['nonadditive_stage_observations']
        for item in observations.values():
            e.bind(item['receipt_path'],item['receipt_sha256'])
            artifacts.append(e.descriptor(item['receipt_path']))
    return {'values':values,'derivations':derivations,'nonadditive_historical_stage_observations':observations,
        'artifacts':list({x['path']:x for x in artifacts}.values()),
        'scope':'Intrinsic per-recipe fitting and full dependency closure; observed call sums on a shared host. Source/preparation components are nonadditive shared observations and must not be summed across dimensions or recipes. Original projection calls include exposed development queries. Filtering to the retained reference panel changes delivered coordinate bytes, not historical fit/projection work. The1M support projection was made for the whole1M population, so main/retained entries retain that full recorded cost. Unknown complete lifecycle runtime is not zero.'}


def cost_spec(ledger,kind,case,label,record):
    metrics={k:{'kind':'json_number','artifact':ledger,'keys':['records',kind,case,label,'values',k],
        'unit':('bytes' if 'bytes' in k else 'seconds' if 'seconds' in k else 'count'),
        'scope':record['scope']} for k in record['values']}
    groups={'fitting':[k for k in metrics if k.startswith('fit_') or k=='CSR_schedule_checks'],
        'source_and_graph':[k for k in metrics if 'source_component' in k or k=='graph_seconds_isolated'],
        'reference_projection':['reference_projection_call_seconds'],
        'payload':[k for k in metrics if 'bytes' in k],
        'preprocessing':[k for k in metrics if 'preparation_component' in k or k=='preprocessing_seconds_isolated']}
    reasons={'source_and_graph':'Shared source stages combine operations; search/index lifetime and graph construction are not all isolated.',
        'preprocessing':'Shared observed preparation retained where available; isolated full preprocessing runtime remains unknown.'}
    if label=='retained_incumbent': reasons.update(fitting='Historical full fitting schedule and wall time not recoverable from the retained control ledger.',reference_projection='Historical full reference placement time unknown; incremental query work is measured separately.')
    components={k:{'scope':record['scope'],'artifacts':[ledger]+record['artifacts'],'measured_metrics':v,
        **({'unmeasured_reason':reasons[k]} if k in reasons else {})} for k,v in groups.items()}
    components['query_placement']={'scope':'Actual complete placement dependency closure, deduplicated once; source search is reported separately.','runtime':'unique_main_evaluation_dependencies'}
    return {'scope':record['scope'],'metrics':metrics,'components':components}


def run(release):
    e=Evidence(); release=Path(release); manifest=read(release/'manifest.json')
    for f,digest in manifest.items():e.bind(release/f,digest)
    e.bind(release/'manifest.json')
    cat=e.descriptor(H/'fresh-validation-catalog-v7/catalog.json'); maincat=read(cat['path'])
    widecat=e.descriptor(H/'fresh-wide-catalog-v2/catalog.json'); wc=read(widecat['path'])
    retainedcat=e.descriptor(H/'fresh-incumbent-catalog-v1/catalog.json')
    main=[r for r in maincat['recipes'] if r['label'] in BASE or (r['name'] in CORE and r['label'] in SCALE)]
    chosen={key(r) for r in main}; wide=[r for r in wc['recipes'] if r['recipe_key'] in chosen]
    retained=[r for r in main if r['name']=='openalex']+[{'name':'openalex','dimension':d,'label':'retained_incumbent','kind':'retained_incumbent'} for d in [2,3]]
    assert (len(main),len(wide),len(retained))==(80,48,14)
    groups={'main':main,'wide':wide,'retained':retained}
    ledger={'status':'frozen_lifecycle_evidence_before_fresh_outcomes','utc':now(),'records':{}}
    axes={}
    for name in {r['name'] for r in main}:
        p=H/'fresh-validation-scale-canary-source-v1'/name/'labels.json';e.bind(p)
        axes[name]=list(read(p))+['boundary']
    for kind,recipes in groups.items():
        ledger['records'][kind]={}
        for recipe in recipes:
            case=f"{recipe['name']}-{recipe['dimension']}d"
            ledger['records'][kind].setdefault(case,{})[recipe['label']]=cost_record(e,kind,recipe)
    ledger['bindings']=copy.deepcopy(e.bindings)
    freeze(H/COSTS,ledger); ld=e.descriptor(H/COSTS)
    contracts={}; blocks={}
    for kind,recipes in groups.items():
        b=[15,250,2000,16000]+([64000] if kind=='wide' else [])
        block={'report_stage':f'final-fresh-{kind}-report-v1','rules':{},'costs':{}}
        if kind!='main':block['intent_name']=WIDE if kind=='wide' else RETAINED
        contract={'contrasts':{},'budgets':b,'cohorts':{'eligible_minimum_queries':40,'geometry_support_prefix_rows':65536,
            'boundary_owner_fraction_threshold':.8,'axes_by_representation':{n:axes[n] for n in {r['name'] for r in recipes}}},
            'metrics':{'truth_k':15,'source_tie_tolerance':1e-12,'global_denominator':15},
            'inference':{'draws':20000,'seed':SEED,'unit':'unique query family','family':'All frozen candidate/control/budget contrasts in one representation,dimension,reference-population case; no pooled dataset claim.'},
            'margins':{'B15_minimum_gain':.005,'other_budgets_noninferiority_floor':-.005,'units':'recall fraction;0.005 is0.5 percentage points',
                'rationale':'Research acceptance tolerances chosen after exploration and before new outcomes; minimum useful local gain and small allowed broad loss. These are not tuned per dataset or calibrated by subgroup outcomes.'},
            'decision_rule':{'assessment_block':kind,'schema':'quality_cohort_transition_cost_v1'},'scope_limits':SCOPE}
        artifacts={ld['path']:ld}
        for name,d in sorted({(r['name'],r['dimension']) for r in recipes}):
            case=f'{name}-{d}d';labels=[r['label'] for r in recipes if (r['name'],r['dimension'])==(name,d)]
            candidates=[l for l in labels if l!='retained_incumbent'] if kind=='retained' else [l for l in ['backbone_fine15','backbone_blend_local50','million200'] if l in labels]
            rules=[];columns=[];block['costs'][case]={}
            for label in labels:
                rec=ledger['records'][kind][case][label];block['costs'][case][label]=cost_spec(ld,kind,case,label,rec)
                for a in rec['artifacts']:artifacts[a['path']]=a
            for candidate in candidates:
                controls=['retained_incumbent'] if kind=='retained' else (['large800'] if candidate=='million200' else ['large_flat263long','large_flat413long'])
                cs=[{'candidate':candidate,'control':c,'budget':v,'minimum_delta':.005 if v==15 else -.005} for c in controls for v in b]
                columns+=cs
                rules.append({'schema':'quality_cohort_transition_cost_v1','name':name,'dimension':d,'references':NREF[kind],
                    'candidate':candidate,'controls':controls,'budgets':b,
                    'contrasts':[{k:v for k,v in c.items() if k!='candidate'}|{'comparison':'lower_bound_ge'} for c in cs],
                    'cohort_guard':{'minimum_queries':40,'axes':axes[name],'minimum_descriptive_delta':-.02},
                    'maximum_query_loss_fraction':.35,'transition_guard':{'maximum_loss_fraction':.05,'minimum_mean_delta':0.},
                    'cost_limits':{'fit_row_epochs':209715200,'fit_calls':17,'support_coordinate_bytes':1048576*d*4,
                        'reference_coordinate_route_bytes':32*NREF[kind],'query_placement_passes':2}})
            contract['contrasts'][case]=columns;block['rules'][case]=rules
        contract['cost_basis']={'artifacts':list(artifacts.values()),'scope':'Bound lifecycle components; intrinsic work counted once. Limits cap measured research work and coordinate storage, not isolated end-to-end latency. Query/search costs remain fully reported. Unknown phases remain explicit; no total-runtime or production guarantee.'}
        contracts[kind]=contract;blocks[kind]=block
    implementation={str(release/f):digest for f,digest in manifest.items()}
    rintent=read(H/'fresh-incumbent-canary-intent-v1.json')
    rintent={k:v for k,v in rintent.items() if k not in ['canary_requirements','resources','scope','utc']}
    rintent.update(status='frozen_fresh_retained_comparison',utc=now(),mode='fresh',base_intent_name=MAIN)
    for phase in ['native','source','conditional','local','evaluation']:
        rintent[phase+'_stage']=f'final-fresh-retained-{phase}-v1'
    rintent['scope']=SCOPE
    freeze(H/RETAINED,rintent)
    contracts['retained'].update(reference_rows=217782,catalog=retainedcat,
        source_search_policy='qualified_rebuilt_ANN;placement_replay_uses_recorded_old_neighbors',
        canary=e.stage('fresh-incumbent-report-canary-v1'),companion_intent_sha256=sha(H/RETAINED),
        candidate_qualification_stages=[e.stage('fresh-retained-scale-candidate-canary-v1')])
    contracts['wide'].update(references=1048576,catalog=widecat,recipe_keys=[r['recipe_key'] for r in wide],
        implementation_bindings=implementation,canary_stages=[e.stage('fresh-wide-scale-canary-report-v1')])
    contract=contracts['main'];contract.update(status='frozen_before_first_fresh_source_outcome',utc=now(),catalog=cat,
        reserved_registry_sha256=REGISTRY_SHA,recipe_keys=[key(r) for r in main],reference_population={'rows':262144,'scope':'Held-out reference panel; support and fresh families are disjoint.'},
        implementation_bindings=implementation,canary_stages=[e.stage('fresh-validation-scale-canary-report-v1')],
        incumbent_comparison=contracts['retained'],wide_reference_comparison=contracts['wide'],
        selection_basis={'primary':'parent263/local100 exclusive local view atB15; its frozen parent at all broad budgets. Compare both parent263 and rowepoch-matched flat413.',
            'diagnostic':'Fixed50percent parent/local static blend. Chosen as the neutral midpoint, not the best development fraction; expected intermediate-budget tradeoff must survive fresh queries.',
            'scale':'1M support200 versus262K support800, both209715200rowepochs; different search, edges, projection and observed wall costs remain measured.',
            'replication':'All8representations for hierarchy/blend;4representations/3corpora for support and1M-reference expansion.2Dand3D fixed before opening.',
            'excluded':'No new seam strength, zoom threshold, support sampling, extra seed or blend fraction tuned on fresh data. All exploratory studies retained in the report.',
            'evidence':[e.descriptor(H/n) for n in ['backbone-hierarchy-findings-v1.json','backbone-static-blend-findings-v1.json','million-support-findings-v1.json','hierarchy-wide-extension-findings-v2.json']],
            'qualification':e.stage('fresh-scale-validation-pipeline-audit-v1')})
    assessment={'status':'frozen_final_assessment_before_fresh_outcomes','utc':now(),'main_intent_name':MAIN,
        'score_witness_positions':np.linspace(0,2047,32).astype(int).tolist(),'blocks':blocks,
        'implementation_bindings':{f:manifest[f] for f in CODE},'implementation_qualification':e.stage('final-assessment-qualification-v1')}
    # Complete schema and actual cost parsing, without asking any source engine for queries.
    w=SimpleNamespace(mode='fresh',intent_path=H/MAIN,recipes=main,contract=contract,bind=e.bind)
    coverage=validate_design(w,assessment)
    freeze(H/ASSESSMENT,assessment);contract['final_assessment']=e.descriptor(H/ASSESSMENT)
    freeze(H/CONTRACT,contract)
    mintent={'status':'frozen_fresh_main_comparison','utc':now(),'mode':'fresh','catalog':cat,
        'recipe_keys':[key(r) for r in main],'opening_contract':e.descriptor(H/CONTRACT),
        **{p+'_stage':f'final-fresh-main-{p}-v1' for p in ['source','evaluation','report']},'scope':SCOPE}
    freeze(H/MAIN,mintent)
    wintent={'status':'frozen_fresh_wide_comparison','utc':now(),'mode':'fresh','main_intent':e.descriptor(H/MAIN),
        'catalog':widecat,'recipe_keys':contracts['wide']['recipe_keys'],
        **{p+'_stage':f'final-fresh-wide-{p}-v1' for p in ['source','evaluation','report']},'scope':SCOPE}
    freeze(H/WIDE,wintent)
    freeze(H/'final-fresh-nomination-metadata-check-v1.json',{'status':'passed','utc':now(),'coverage':coverage,
        'contrast_counts':{kind:sum(len(x) for x in c['contrasts'].values()) for kind,c in contracts.items()},
        'files':{n:sha(H/n) for n in [COSTS,ASSESSMENT,CONTRACT,MAIN,WIDE,RETAINED]},
        'constructor':e.descriptor(release/Path(__file__).name),'release_manifest':e.descriptor(release/'manifest.json'),
        'reserved_arrays_read':False,'production_opening_check_still_required':True})
    print(coverage,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--release',required=True);run(p.parse_args().release)
