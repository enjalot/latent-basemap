"""Whole source-to-coordinate costs for the H41 frozen inference contract."""
import time
ENTRY_TIME=time.monotonic()
from .common import *
from . import chart_neighbor_objective as study,chart_resolution_depth_performance as prior
from .reference_identity_cache import clone
import sys


def run(ds):
    def record(path,value):
        if Path(path).name=='performance.json':value=dict(value,scope='H41wholeexisting-source/PCA+65krootlookup+routing+native3Doperation. Teacher,H25baseline,newneighborhoodloss;threealternatingorderedwarmrequestsat1/32/256/1024,coldnewmodel. Trainingpairbanksnotneededforinference. Encoder/staticindex/render/networkexcluded;notproductiontailorcausaltimingclaim.')
        immutable(path,value)
    clone(prior.run,study=study,ENTRY_TIME=ENTRY_TIME,immutable=record)(ds)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
