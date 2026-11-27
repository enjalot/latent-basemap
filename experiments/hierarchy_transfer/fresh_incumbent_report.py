"""Qualification or frozen fresh inference against strong retained controls."""
import argparse
import copy
import os
from pathlib import Path
import time
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now
from fresh_incumbent_math import Strong
from fresh_validation_math import upstream
from fresh_validation_report import case, plots
from report_metric import export

def run(intent_name):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); s = Strong(intent_name); w = s.w
    stages = {label: s.upstream(label) for label in ['native', 'source', 'conditional', 'local', 'evaluation']}
    evaluation, er = stages['evaluation']
    for r in er['records']:
        root = evaluation/r['case']/r['label']; w.bind(root/'complete.json', r['receipt_sha256'])
        receipt = w.receipt(root)
        for f, digest in receipt['files'].items(): w.bind(root/f, digest)
    figures, records = {}, []
    if s.mode == 'development_canary':
        assert stages['native'][1]['native_bitexact'] and stages['native'][1]['common_truth_bitexact']
        assert stages['source'][1]['source_rebuild_qualified']
        assert stages['conditional'][1]['conditional_bitexact'] and stages['local'][1]['local_mix_bitexact']
        assert er['retained_scores_bitexact']
        write(out/'canary-qualification.json', {'status': 'passed', 'utc': now(), 'queries': er['queries'],
            'catalog_sha256': s.intent['catalog']['sha256'], 'native_bitexact': True, 'conditional_bitexact': True,
            'local_mix_bitexact': True, 'retained_scores_bitexact': True, 'common_truth_bitexact': True,
            'source_rebuild_qualified': True, 'source_search_policy': stages['source'][1]['source_search_policy'],
            'recorded_vs_rebuilt_source_agreement': stages['source'][1]['recorded_vs_rebuilt_source_agreement'],
            'implementation_bindings': {str(p): sha(p) for p in Path(__file__).parent.glob('fresh_incumbent*.py')},
            'fresh_queries_opened': False, 'scientific_comparisons': False})
    else:
        source = H/w.intent['source_stage']; upstream(w, source, allow_source_reuse=True)
        # Use the same full inference/cohort implementation with a separately
        # frozen strong-control family and the correct common population size.
        proxy = copy.copy(w); proxy.recipes = [r for r in w.recipes if r['name'] == 'openalex']
        proxy.recipes += [{'name': 'openalex', 'dimension': d, 'label': 'retained_incumbent'} for d in [2, 3]]
        proxy.contract = {**w.contract, **s.block}
        for descriptor in s.block['cost_basis']['artifacts']: w.bind(descriptor['path'], descriptor['sha256'])
        for d in [2, 3]: records.append(case(proxy, 'openalex', d, evaluation, source, out, reference_rows=s.nref))
        figures = plots(records, out)
        contrasts, cohorts = [], []
        for r in records:
            for j, c in enumerate(r['contrasts']):
                lo, hi = c['conditional_family_adjusted95_percentile_interval']
                contrasts.append({'representation': 'openalex', 'dimension': r['dimension'], 'candidate': c['candidate'],
                    'control': c['control'], 'budget': c['budget'], 'delta_pp': 100*c['delta'], 'CI_low_pp': 100*lo,
                    'CI_high_pp': 100*hi, 'frozen_margin_pp': 100*c['minimum_delta'], 'clears_margin': c['clears_frozen_conditional_margin'],
                    'query_loss_fraction': c['loss_fraction']})
                for axis, groups in r['cohorts'].items():
                    for group, values in groups['groups'].items():
                        cohorts.append({'dimension': r['dimension'], 'axis': axis, 'group': group,
                            'queries': values['queries'], 'eligible': values['eligible'], 'contrast_index': j,
                            'candidate': c['candidate'], 'control': c['control'], 'budget': c['budget'], 'delta_pp': 100*values['delta_means'][j]})
        export(out/'contrasts.csv', contrasts); export(out/'cohorts.csv', cohorts)
        write(out/'cost-basis.json', s.block['cost_basis'])
    s.finish(out, seconds=time.monotonic()-tick, figures=figures,
        files={p.name: sha(p) for p in out.iterdir() if p.is_file() and p.suffix in ['.csv', '.png']},
        cases=[{'dimension': r['dimension'], 'receipt_sha256': sha(out/f"openalex-{r['dimension']}d"/'complete.json')} for r in records],
        canary_qualification_sha256=sha(out/'canary-qualification.json') if s.mode == 'development_canary' else None,
        fresh_quality_opened=s.mode == 'fresh', automatic_production_promotion=False)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--intent-name', required=True)
    with threadpool_limits(limits=2): run(p.parse_args().intent_name)
