"""Index and validate the adaptive-export addendum to the frozen main report."""
from .common import *
import re
import numpy as np


def run():
    previous_path = ROOT/'reports/final-delivery-validation-v1.json'
    previous = read(previous_path)
    assert previous['status'] == 'passed'
    for binding in previous['documents'] + previous['figures']:
        assert bind(binding['path']) == binding
    manifest_path = ROOT/'delivery/joint-8m-adaptive-v1/manifest.json'
    manifest = read(manifest_path)
    assert manifest['status'] == 'complete' and manifest['no_new_fit_or_parameter_selection']
    parent = read(manifest['parent_bundle']['path'])
    assert bind(manifest['parent_bundle']['path']) == manifest['parent_bundle']
    assert parent['selected_fit'] == manifest['parent_fit']
    counts = np.array([tile['points'] for tile in parent['tiles']], dtype=np.int64)
    total_files = payload = 0
    for policy in manifest['policies']:
        for binding in [policy['fit'],policy['score'],policy['partition']]:
            assert bind(binding['path']) == binding
        score = read(policy['score']['path'])
        assert score['identity']['fit'] == policy['fit']
        assert score['global_recall'] == policy['global_recall']
        grouped = np.zeros(512, dtype=np.int64)
        for tile in policy['tiles']:
            path = manifest_path.parent/tile['file']
            assert sha(path) == tile['sha256']
            assert path.stat().st_size == tile['bytes'] == tile['points']*24
            original = parent['tiles'][tile['parent512']]
            assert tile['ancestor256'] == original['ancestor']
            assert np.all(np.array(tile['lower']) >= np.array(original['lower']))
            assert np.all(np.array(tile['upper']) <= np.array(original['upper']))
            grouped[tile['parent512']] += tile['points']
            total_files += 1
            payload += tile['bytes']
        np.testing.assert_array_equal(grouped, counts)
        assert len(policy['tiles']) == policy['leaves']
    assert total_files == 1287 and payload == 384000000
    index = ROOT/'delivery/README.md'
    assert not index.exists()
    index.write_text('''# OpenAlex tiled-map campaign, 24 October 2026

Campaign window: 02:01–14:01 UTC. The [research report](final-report.md)
contains the recipe audit, controlled results, failures, costs and next experiments.
The [overview](frontier-v6.png) separates the evaluation conditions.

The strongest 8M joint map reaches 28.794% recall@15 (optimizer repeat
28.687%). Queries participate in that fit. A separate map excludes queries
from reference fitting and reaches 26.445% after independent query placement.
These are exposed development results. Small fitted maps reach 36.253% in
2D and 38.188% in 3D; they are different evaluation panels.

## Viewer data

- [8M joint map](joint-8m-tiles-v1/README.md): 512 tiles, three exact coordinate views, 448 MB.
- [8M adaptive children](joint-8m-adaptive-v1/README.md): 617- and 670-leaf policies, 192 MB each. Mean query-tile loading falls 10.21% or 13.33%; recall@15 is 28.743% or 28.722%.
- [8M references with independent queries](reference-8m-tiles-v1/README.md): 512 reference tiles, 192 MB, plus a 262 KB query layer.
- [10M parent/child hierarchy](hierarchy-source10-10m-v1/README.md): 512 tiles, exact parent/child views and adaptive pruning policies, 400 MB.

All bundles preserve stable int64 identities, evaluated FP64 coordinates and
original parent ownership. Adaptive leaf IDs are policy-specific; their parent
and ancestor IDs support navigation across levels. Each README includes a loader.
Payload reductions are counts of points loaded, not measured viewer latency.

## Figures and provenance

- [Condition overview](frontier-v6.png), [frozen-support hierarchy](hierarchy-frontier-v2.png), and [extra levels on the strongest map](joint-hierarchy-frontier-v1.png). Each has PDF, SVG and CSV companions.
- [All 62 registered rounds](final-rounds.csv) and [detailed catalog](final-rounds.json), including a related-literature adaptation in every round.
- [Main artifact validation](../reports/final-delivery-validation-v1.json), [adaptive-export addendum](../reports/final-delivery-addendum-v1.json), and [source audit](../reports/final-source-snapshot-audit.json).
- [Campaign accounting snapshot](../reports/final-campaign-inventory.json); the later closure snapshot includes final packaging jobs.

The adaptive export is an addendum created after the main report was frozen.
It packages previously scored coordinates without a new fit, score, or policy
selection. All earlier reports, audits and export manifests remain unchanged.
''')
    out = ROOT/'reports/final-delivery-addendum-v1.json'
    assert not out.exists()
    documents = [index, manifest_path.parent/'README.md']
    links = []
    for document in documents:
        for target in re.findall(r'\[[^\]\n]+\]\(([^)\n]+)\)', document.read_text()):
            if target.startswith(('https:', 'http:', '#')):
                continue
            path = Path(target)
            if not path.is_absolute():
                path = (document.parent/path).resolve()
            assert path.exists() or path == out, str(path)
            links.append(dict(document=str(document),target=str(path)))
    write(out,dict(status='passed',completed_utc=now(),primary_validation=bind(previous_path),
        primary_documents_and_figures_unchanged=True,adaptive_manifest=bind(manifest_path),
        all_adaptive_file_hashes_replayed=True,adaptive_files=total_files,adaptive_payload_bytes=payload,
        all_original_parent_populations_replayed=True,all_child_bounds_inside_original_parent=True,
        fits_scores_and_manifest_recall_bound=True,checked_local_links=links,
        documents=[bind(p) for p in documents],source=bind(Path(__file__)),
        no_new_fit_scoring_or_policy_selection=True))
    print('DELIVERY ADDENDUM PASSED',total_files,'adaptive tiles',len(links),'links',flush=True)


if __name__ == '__main__':
    run()
