"""Read immutable v2 fit outputs; write a separate scoring-only successor."""
import sys
from pathlib import Path
sys.path.insert(0,'/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-3d-code-v2')
import refinement_3d_common as source
from refinement_3d_common import *

SOURCE,SOURCECODE=source.STUDY,source.CODE
STUDY,CODE=C/'native-refinement-3d-score-v3',C/'native-refinement-3d-score-code-v3'


def qualify(inputs=True):
    plan=source.qualify(inputs)
    execution=read(STUDY/'execution.json')
    checked(STUDY/'contract.json',execution['contract_sha256'])
    checked(CODE/'manifest.json',execution['manifest_sha256'])
    for name,digest in read(CODE/'manifest.json').items():
        checked(CODE/name,digest)
    own=read(STUDY/'contract.json')
    checked(SOURCE/'contract.json',own['scientific_contract_sha256'])
    if inputs:
        for path,digest in own['input_sha256'].items():
            guard();checked(path,digest)
    assert own['family_size']==135 and own['scientific_settings_unchanged']
    return dict(plan,program_window_seconds=own['program_window_seconds'])


def require_decision():
    decision=read(STUDY/'decision.json')
    checked(STUDY/'contract.json',decision['contract_sha256'])
    checked(CODE/'manifest.json',decision['manifest_sha256'])
    assert decision['decision']=='recover_completed_3d_fit_scoring'
    assert decision['review_summary'] and not decision['automatic_further_extension']
    for path,digest in decision['evidence_sha256'].items():
        checked(path,digest)
    for path in [SOURCE/'terminal.json',SOURCE/'fit/terminal.json',SOURCE/'score-and-audit.log',STUDY/'preparation.json']:
        assert str(path) in decision['evidence_sha256']
    assert read(SOURCE/'terminal.json')['status']=='incomplete'
    assert read(SOURCE/'fit/terminal.json')['status']=='complete'
    assert not alive(read(SOURCE/'window.json')['controller'])
    assert not any((SOURCE/n).exists() for n in ['maps','scores','summary.json'])
    return decision


def window():
    w=read(STUDY/'window.json')
    checked(STUDY/'contract.json',w['contract_sha256'])
    checked(STUDY/'decision.json',w['decision_sha256'])
    return w
