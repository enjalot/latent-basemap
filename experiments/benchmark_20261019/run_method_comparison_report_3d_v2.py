"""Runner for the registered OpenAlex N3 versus U3-d 2M comparison.

Uses the unchanged v3 input validator and six-budget report arithmetic. It is
not an executable production job until accepted 3D score reviews exist and a
manager admission binds the input bundle and this runner.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import numpy as np

try:
    from . import run_method_comparison_report_v3 as base_runner
    from . import method_comparison_report_adapter_v3 as six_budget
    from . import method_comparison_report_3d_adapter_v2 as adapter
except ImportError:
    import run_method_comparison_report_v3 as base_runner
    import method_comparison_report_adapter_v3 as six_budget
    import method_comparison_report_3d_adapter_v2 as adapter


def file_sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()


def validate_bundle(bundle_path, *, load_values=False):
    bundle, registration, cells=base_runner.validate_bundle(bundle_path,load_values=load_values)
    adapter.validate_registered_bundle(bundle,cells)
    # Validate dimensional identity from the actual summary metadata in both
    # metadata-only preflight and numerical execution, before array loading.
    for record in cells:
        method = record["cell"]["method"]
        for panel in record["cell"]["panels"]:
            summary_path = Path(panel["summary"]["path"])
            summary = json.loads(summary_path.read_text())
            identity = summary.get("comparison_identity", {})
            if identity.get("map_dimensions") != 3:
                raise ValueError(f"{method} summary is not a 3D score panel: {summary_path}")
            if identity.get("method") != method or identity.get("training_rows") != 2_000_000:
                raise ValueError(f"{method} summary identity differs from bundle: {summary_path}")
            if identity.get("query_role") != panel["query_role"]:
                raise ValueError(f"{method} summary query role differs from bundle: {summary_path}")
            expected_source_panel = panel.get("source_reference_panel", panel["reference_panel"])
            if identity.get("reference_panel") != expected_source_panel:
                raise ValueError(f"{method} summary reference role differs from bundle: {summary_path}")
    return bundle,registration,cells


def metadata_preflight(bundle_path, output_path):
    if Path(output_path).exists(): raise FileExistsError(output_path)
    bundle,registration,cells=validate_bundle(bundle_path,load_values=False)
    result={'schema':'benchmark-oa-3d-method-report-metadata-preflight-v2','status':'passed',
            'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
            'scope':'bound manifests, accepted score reviews, six-budget array headers and 3D identities; values not loaded',
            'bundle':{'path':str(Path(bundle_path).resolve()),'sha256':file_sha256(bundle_path)},
            'runner_sha256':file_sha256(__file__),
            'adapter_sha256':file_sha256(Path(adapter.__file__).resolve()),
            'base_runner_sha256':file_sha256(Path(base_runner.__file__).resolve()),
            'base_adapter_sha256':file_sha256(Path(six_budget.__file__).resolve()),
            'methods':[{'dataset_id':x['cell']['dataset_id'],'method':x['cell']['method'],
                        'manifest_id':x['cell']['manifest_id'],'panels':x['panels']} for x in cells],
            'reference_panels':bundle['reference_panels'], 'test_values_read':False}
    Path(output_path).parent.mkdir(parents=True,exist_ok=True)
    Path(output_path).write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    return result


def build_report(bundle_path, output_path):
    if Path(output_path).exists(): raise FileExistsError(output_path)
    bundle,registration,cells=validate_bundle(bundle_path,load_values=True)
    by_method={x['cell']['method']:x for x in cells}
    n3,u3=by_method['N3'],by_method['U3-d']
    comparisons=[]
    for panel in bundle['reference_panels']:
        left=n3['loaded'][f'dev_queries::{panel}']; right=u3['loaded'][f'dev_queries::{panel}']
        if not np.array_equal(left['groups'],right['groups']): raise ValueError('family group order differs')
        if set(left['cohorts'])!=set(right['cohorts']): raise ValueError('cohort dimensions differ')
        for dim,labels in left['cohorts'].items():
            if not np.array_equal(labels,right['cohorts'][dim]): raise ValueError('cohort label order differs')
            comparisons.append({'candidate':'N3','control':'U3-d','reference_panel':panel,
                'query_role':'dev_queries','cohort_dimension':dim,
                'report':adapter.paired_report(left['result'],right['result'],registration,
                    groups=left['groups'],cohort_labels=labels)})
    gaps=[]
    for method,record in by_method.items():
        for panel in bundle['reference_panels']:
            dev=record['loaded'][f'dev_queries::{panel}']['result']
            fitted=record['loaded'][f'fitted_train_prefix4096::{panel}']['result']
            # Both calls use the frozen function; the 3D adapter validates the
            # corresponding dev pair before production report admission.
            gaps.append({'method':method,'reference_panel':panel,
                         'budgets':six_budget.fitted_vs_dev_descriptive_gap(dev,fitted)})
    report={'schema':'benchmark-oa-3d-method-comparison-report-v2',
            'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
            'input_bundle':{'path':str(Path(bundle_path).resolve()),'sha256':file_sha256(bundle_path)},
            'reporting_registration':bundle['reporting_registration'],
            'methods':[{'dataset_id':x['cell']['dataset_id'],'method':x['cell']['method'],
                'manifest_id':x['cell']['manifest_id'],'panels':x['panels']} for x in cells],
            'comparison_results':comparisons,'fitted_vs_dev_descriptive_gaps':gaps,
            'claims':{'dimension':3,'winner_selection':False,'practical_margin_claim':False,
                      'interval':'95% pointwise percentile; conditional on trained models and fixed references'}}
    Path(output_path).parent.mkdir(parents=True,exist_ok=True)
    Path(output_path).write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--input-bundle',required=True);p.add_argument('--output',required=True);p.add_argument('--metadata-only',action='store_true');a=p.parse_args()
    if a.metadata_only: metadata_preflight(a.input_bundle,a.output)
    else: build_report(a.input_bundle,a.output)
if __name__=='__main__': main()
