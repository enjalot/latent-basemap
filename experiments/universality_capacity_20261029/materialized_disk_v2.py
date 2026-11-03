"""Conservative physical allocation plus all active reservations."""
from .common import *
def usage(root,active):
    from .scheduler import campaign_disk_used
    actual=campaign_disk_used(root)
    reserved=sum(v['spec']['disk_gib']*GIB for v in active)
    return dict(physical_allocated_bytes=actual,outstanding_reserved_bytes=reserved,peak_reserved_bytes=actual+reserved,ownership_evidence=[],method='Conservative; no credit for partially materialized active outputs.')
