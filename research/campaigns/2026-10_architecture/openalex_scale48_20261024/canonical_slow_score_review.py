"""Preserve the canonical review while routing one explicitly restarted score."""
from .common import *
from . import canonical_cpu_scores_v2 as scorer, canonical_cpu_score_review_v2 as original

REG=ROOT/'registrations/canonical-slow-score-restart-v1.json'


def receipt_path(jid):
    r=read(REG);entry=next(v for v in read(scorer.REG)['jobs'] if read(v['original_job']['path'])['id']==jid)
    binding=r['replacement_job'] if entry['arguments']==r['arguments'] else entry['job']
    assert bind(binding['path'])==binding;spec=read(binding['path'])
    assert spec['argv'][3:]==entry['arguments'] and not spec['gpu']
    assert spec['argv'][2] in [MODULE+'.canonical_cpu_scores',MODULE+'.canonical_cpu_scores_v2']
    return ROOT/'jobs'/spec['id']/'receipt.json'


def run():
    r=read(REG);scorer.validate()
    assert r['review_adapter']==bind(__file__) and r['qualified_rank_producer']==bind(scorer.__file__)
    assert r['full_rank_qualification']==bind(ROOT/'reports/cpu-box-rank-full-qualification-v1.json')
    routine,proof=original.build(receipt_path=receipt_path,__file__=__file__)
    assert proof==r['review_structural_proof']
    routine('monet-dino-full','U2-n60')


if __name__=='__main__':run()
