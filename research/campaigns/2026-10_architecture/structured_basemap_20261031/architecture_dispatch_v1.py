"""Source-only, deterministic resource planning for the B dispatcher.

This is an advisory launch filter, never an admission or lease authority.
Actual locked admission, storage, source, deadline and GPU lease checks remain
mandatory in the task supervisor. No scientific job is selected or retried here.
"""
from __future__ import annotations

import math


def reservations(active,pending):
    """Count live unpublished supervisors and published jobs once by task ID."""
    result={}
    for spec in (*active,*pending):
        ident=spec['id']
        if ident in result and result[ident]!=spec:raise ValueError('Conflicting active/pending task identity')
        result[ident]=spec
    return list(result.values())


def fits(candidate,occupied,caps):
    roster=reservations(occupied,[candidate])
    if len(roster)!=len(occupied)+1:return False
    for spec in roster:
        if type(spec['workers']) is not int or not 1<=spec['workers']<=4 or type(spec['gpu']) is not bool:
            raise ValueError('Malformed resource reservation')
        if not math.isfinite(spec['memory_gib']) or spec['memory_gib']<=0:raise ValueError('Invalid host reservation')
        if spec['id'] not in caps:raise ValueError('Missing exact task dispatch caps')
    worker_cap=min([4]+[caps[s['id']]['global_workers'] for s in roster])
    host_cap=min([32.]+[caps[s['id']]['global_host_gib'] for s in roster])
    if sum(s['workers'] for s in roster)>worker_cap or sum(s['memory_gib'] for s in roster)>host_cap:return False
    if sum(s['gpu'] for s in roster)>1:return False
    for card_id in {s['card_id'] for s in roster}:
        card=[s for s in roster if s['card_id']==card_id]
        if sum(s['memory_gib'] for s in card)>min(caps[s['id']]['card_host_gib'] for s in card):return False
    return True


def plan(ready,occupied,caps):
    """GPU first with deterministic, quality-blind first-fitting backfill.

    If another GPU task is already occupied, CPU work can fill its remaining
    capacity. Otherwise an unlaunchable ready GPU reserves room against CPU
    refills until existing work drains. A later smaller GPU task may backfill
    if it fits; that actual reservation replaces the virtual reservation.
    Ordering is task ID, never observed scientific outcomes. This changes
    scheduling only, never
    dependency predicates, scientific rosters or registered resource bounds.
    """
    if len({s['id'] for s in ready})!=len(ready):raise ValueError('Duplicate ready task')
    occupied=reservations(occupied,[]);chosen=[];held={}
    ordered=sorted(ready,key=lambda s:(not s['gpu'],s['id']))
    waiting_gpu=None
    for spec in ordered:
        if spec['gpu']:
            if fits(spec,occupied,caps):
                chosen.append(spec);occupied.append(spec);waiting_gpu=None
            else:
                held[spec['id']]='Resource wait: GPU, workers or host reservation'
                if not any(s['gpu'] for s in occupied) and waiting_gpu is None:waiting_gpu=spec
            continue
        protected=occupied+([waiting_gpu] if waiting_gpu is not None else [])
        if fits(spec,protected,caps):
            chosen.append(spec);occupied.append(spec)
        else:held[spec['id']]='Resource wait: occupied/pending capacity or protected ready GPU capacity'
    return chosen,held
