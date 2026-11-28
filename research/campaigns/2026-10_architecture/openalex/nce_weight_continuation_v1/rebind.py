"""Rebind study identity while preserving the complete scientific parent state."""
from state import cpu_copy,digest

def scientific_digest(saved):
    return digest({k:v for k,v in saved.items() if k!='binding'})

def rebind(saved,bound):
    assert saved['completed_additional']==100000
    assert saved['binding']['case']['name']==bound['case']['parent']
    assert saved['binding']['case']['kernel']==bound['case']['kernel']
    assert saved['binding']['case']['dimension']==bound['case']['dimension']
    assert saved['binding']['case']['m']==500.
    before=scientific_digest(saved)
    result=cpu_copy(saved);result['binding']=bound
    assert scientific_digest(result)==before==scientific_digest(saved)
    return result
