"""Add the existing coordinate/ID check to the six earlier 512K reviews."""
import json
from pathlib import Path

from .bootstrap import ROOT, sha, write
from .review_scores import coordinate_identity


def bind(path):
    return dict(path=str(path), sha256=sha(path))


def main():
    key = 'oa-524288-N2-common-v3'
    review_path = ROOT/'reports/score-reviews'/key/'review.json'
    plan_path = ROOT/'reports'/f'{key}-score-plan.json'
    original = json.loads(review_path.read_text())
    plan = json.loads(plan_path.read_text())
    assert original['status'] == 'passed' and not original['sealed_test_opened']
    assert original['score_plan_sha256'] == sha(plan_path)
    assert len(original['panels']) == len(plan['jobs']) == 6
    expected_fit = bind(ROOT/'correction'/key/'fit_receipt.json')
    panels = []
    for old, spec_path in zip(original['panels'], plan['jobs']):
        assert 'coordinate_identity' not in old
        assert bind(old['summary']['path']) == old['summary']
        assert bind(old['job_receipt']['path']) == old['job_receipt']
        spec = json.loads(Path(spec_path).read_text())
        assert old['job_receipt']['path'] == str(ROOT/'jobs'/spec['id']/'receipt.json')
        assert spec['expected_outputs'][0] == old['summary']['path']
        identity = coordinate_identity(old['summary']['path'], spec)
        assert identity['status'] == 'passed' and identity['fit_receipt'] == expected_fit
        panels.append(dict(summary=old['summary'], job_receipt=old['job_receipt'],
                           coordinate_identity=identity))
    output = ROOT/'reports'/f'{key}-coordinate-identity-supplement-v1.json'
    assert not output.exists()
    write(output, dict(schema='legacy-public-score-coordinate-supplement-v1', status='passed',
        original_review=bind(review_path), score_plan=bind(plan_path), panels=panels,
        source_code=bind(Path(__file__)),
        identity_checker=bind(Path(__file__).with_name('review_scores.py')),
        sealed_test_opened=False, source_vectors_read=False,
        scope='Every scored public coordinate and stable ID checked against the reviewed fit and registered role order; existing scores and reviews remain unchanged.'))
    print(json.dumps(dict(status='passed', panels=len(panels), output=str(output))))


if __name__ == '__main__':
    main()
