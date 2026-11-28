"""Original M4 discrete-view switching and registry-only rectangle entry."""
from pathlib import Path
import math,sys,time,traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_m4_diagnostics_v2 import array,quantiles
from .owner_p1_profiles_v1 import unbundle
from .owner_m1_navigation_v1 import neighbors
from .owner_r4_truth_v1 import bundle


def owner_at(tree,x,y):
    key=''
    while not tree['nodes'][key]['leaf']:
        node=tree['nodes'][key];key+='0' if (x,y)[node['axis']]<=node['threshold'] else '1'
    return int(tree['nodes'][key]['owner'])


def rectangles(tree):
    output={}
    def walk(key,lower,upper):
        node=tree['nodes'][key]
        if node['leaf']:output[int(node['owner'])]=(tuple(lower),tuple(upper));return
        axis=node['axis'];cut=node['threshold'];left=list(upper);left[axis]=cut;right=list(lower);right[axis]=cut
        walk(key+'0',lower,left);walk(key+'1',right,upper)
    walk('',[-math.inf,-math.inf],[math.inf,math.inf]);return output


def switch_view(owner,destination,root,views,release,requested):
    if release!=requested:return 'RELEASE_MISMATCH',None
    if destination=='root':return 'OK_ROOT',root.copy()
    target,view=destination
    if target not in range(16) or view not in range(3):return 'INVALID_VIEW',None
    if target!=owner:return 'INELIGIBLE',None
    return 'OK_DETAIL',views[view].copy()


def select_region(tree,registry,bounds,default,counts,release,requested):
    if release!=requested:return dict(status='RELEASE_MISMATCH')
    if len(bounds)!=4 or not all(math.isfinite(float(x)) for x in bounds):return dict(status='INVALID_INPUT')
    xmin,ymin,xmax,ymax=map(float,bounds)
    if xmax<xmin or ymax<ymin:return dict(status='INVALID_BOUNDS')
    dx=xmax-xmin;dy=ymax-ymin
    if dx==0 and dy==0:
        owner=owner_at(tree,xmin,ymin)
        return dict(status='OK_POINT',views=[dict(owner=owner,view=int(default[owner]),NO_FIT_OWNER=int(counts[owner])==0)],point_covered=True,omitted_area_fraction=None,truncated=False)
    if dx==0 or dy==0:return dict(status='UNSUPPORTED_LINE_RECTANGLE',views=[],omitted_area_fraction=None)
    area=dx*dy
    if not math.isfinite(dx) or not math.isfinite(dy) or not math.isfinite(area) or area<=0:return dict(status='INVALID_NUMERIC_AREA')
    intersections=[]
    for owner,(lo,hi) in registry.items():
        w=max(0.,min(xmax,hi[0])-max(xmin,lo[0]));h=max(0.,min(ymax,hi[1])-max(ymin,lo[1]));a=w*h
        if not math.isfinite(a):return dict(status='INVALID_NUMERIC_AREA')
        if a>0:intersections.append((a,owner))
    intersections.sort(key=lambda v:(-v[0],v[1]));chosen=intersections[:4]
    raw=1-math.fsum(a for a,_ in chosen)/area
    if raw < -1e-12 or raw > 1+1e-12:raise AssertionError('Materially invalid omitted area')
    all_area=math.fsum(a for a,_ in intersections)
    if abs(all_area/area-1)>1e-12:raise AssertionError('Frozen owner rectangles fail area partition')
    return dict(status='OK',views=[dict(owner=c,view=int(default[c]),intersection_area=a,NO_FIT_OWNER=int(counts[c])==0) for a,c in chosen],intersected_owners=len(intersections),truncated=len(intersections)>4,omitted_area_fraction=min(1.,max(0.,raw)),raw_omitted_area_fraction=raw,roundoff_clamped=raw<0 or raw>1,rectangle_area=area)


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);start=time.monotonic();guard=threadpool_limits(1)
    try:
        source=read(checked(spec['source_result']))['result'];projection=read(spec['projection_result'])['result'];utility=read(spec['utility_result'])['result'];tree=read(checked(projection['tree']));registry=rectangles(tree)
        release=spec['scientific']['sha256'];root={role:array(projection['root'][role]) for role in ('G','query','reference')};owners={role:array(projection['owners'][role]) for role in root}
        if len(registry)!=16:raise AssertionError('Original16 owner registry required')
        # Reference root cache covers1M; this original M4 role owns only262144.
        root={role:values[:len(owners[role])] for role,values in root.items()}
        for role in root:
            got=np.array([owner_at(tree,float(x),float(y)) for x,y in root[role]],np.int32)
            if not np.array_equal(got,owners[role]):raise AssertionError('Registry point owner differs: '+role)
        lower=np.quantile(root['G'].astype(np.float64),.01,axis=0,method='linear');upper=np.quantile(root['G'].astype(np.float64),.99,axis=0,method='linear');span=upper-lower
        boxes=[]
        for ix,x in enumerate(np.linspace(lower[0],upper[0],8)):
            for iy,y in enumerate(np.linspace(lower[1],upper[1],8)):
                for fraction in (1/64,1/16,1/4,1):
                    half=.5*fraction*span;boxes.append(dict(id=f'g{ix}-{iy}-s{fraction}',bounds=[float(x-half[0]),float(y-half[1]),float(x+half[0]),float(y+half[1])],width_fraction=fraction))
        checks={};cases={};summaries={};switches={}
        for bank in ('I','D'):
            named=array(projection['maps'][bank]['query']);accepted=rejected=0
            for row,owner in enumerate(owners['query']):
                for view in range(3):
                    status,value=switch_view(int(owner),(int(owner),view),root['query'][row],named[row],release,release)
                    if status!='OK_DETAIL' or value.tobytes()!=named[row,view].tobytes():raise AssertionError('Named-view switch changed canonical destination')
                    accepted+=1
                status,value=switch_view(int(owner),((int(owner)+1)%16,0),root['query'][row],named[row],release,release)
                if status!='INELIGIBLE' or value is not None:raise AssertionError('Cross-owner switch accepted')
                rejected+=1
                status,value=switch_view(int(owner),'root',root['query'][row],named[row],release,release)
                if status!='OK_ROOT' or value.tobytes()!=root['query'][row].tobytes():raise AssertionError('Root switch unavailable')
            if switch_view(0,'root',root['query'][0],named[0],release,'wrong')[0]!='RELEASE_MISMATCH':raise AssertionError('Switch release mismatch accepted')
            switches[bank]=dict(exact_saved_destination_checks=accepted,ineligible_other_owner_checks=rejected,root_checks=len(named),release_precedence=True,scope='Saved canonical query coordinates and the actual discrete registry/loader operation; neural placement independently qualified by serving consumer.')
            default=utility['fixed'][bank]['selected'];counts=utility['fixed'][bank]['counts']
            fixtures=[('nan',[0,0,math.nan,1],'INVALID_INPUT'),('reversed',[1,0,0,1],'INVALID_BOUNDS'),('line',[0,0,0,1],'UNSUPPORTED_LINE_RECTANGLE'),('point',[0,0,0,0],'OK_POINT'),('overflow',[-1e308,0,1e308,1],'INVALID_NUMERIC_AREA'),('area-underflow',[0,0,1e-300,1e-300],'INVALID_NUMERIC_AREA')]
            checks[bank]={}
            for name,bounds,status in fixtures:
                result=select_region(tree,registry,bounds,default,counts,release,release)
                if result['status']!=status:raise AssertionError('Region guard differs: '+name)
                checks[bank][name]=result
            if select_region(tree,registry,[math.nan]*4,default,counts,release,'wrong')['status']!='RELEASE_MISMATCH':raise AssertionError('Release validation must come first')
            for tier in (65536,262144):
                coords=root['reference'][:tier];membership=owners['reference'][:tier];pop=np.bincount(membership,minlength=16);rows=[]
                for box in boxes:
                    result=select_region(tree,registry,box['bounds'],default,counts,release,release)
                    if result['status']!='OK':raise AssertionError('Finite grid rectangle rejected')
                    chosen=np.array([v['owner'] for v in result['views']],np.int32);xmin,ymin,xmax,ymax=box['bounds'];visible=(coords[:,0]>=xmin)&(coords[:,0]<=xmax)&(coords[:,1]>=ymin)&(coords[:,1]<=ymax)
                    visible_count=int(visible.sum());represented=int((visible&np.isin(membership,chosen)).sum());payload=int(pop[chosen].sum())
                    rows.append(dict(**box,selection=result,payload_rows=payload,payload_ID_and3D_bytes=20*payload,visible_rows=visible_count,visible_rows_in_returned_owners=represented,visible_rows_omitted=visible_count-represented,empty_returned_views=int((pop[chosen]==0).sum()),largest_owner_payload=int(pop[chosen].max()) if len(chosen) else 0))
                key=f'{bank}-{tier}';p=out/'retained'/(key+'-regions.json');write(p,dict(rows=rows));cases[key]=bind(p)
                summaries[key]=dict(rectangles=len(rows),truncated=sum(v['selection']['truncated'] for v in rows),empty_view_incidences=sum(v['empty_returned_views'] for v in rows),payload_rows=quantiles([v['payload_rows'] for v in rows]),omitted_area_fraction=quantiles([v['selection']['omitted_area_fraction'] for v in rows]),visible_rows_omitted=quantiles([v['visible_rows_omitted'] for v in rows]),owner_population=pop.tolist(),overload='Full owner payload statistics, no invented overload threshold.')
        turnover={};point_quality={}
        for panel,path in spec['profile_results'].items():
            saved=read(path)['result']['profiles'];maps={k:unbundle(v['profile']) for k,v in saved.items()};turnover[panel]={};point_quality[panel]={}
            for bank in ('I','D'):
                for a,b in [('view0','view1'),('view0','view2'),('view1','view2'),('fixed','MLP'),('fixed','linear')]:
                    name=bank+'-'+a+'-to-'+b;values=neighbors(maps[bank+'-'+a],maps[bank+'-'+b]);profile=maps[bank+'-'+a];masks={'all':np.ones(len(profile['coverage']),bool),'frozen-boundary':profile['boundary']}
                    masks.update({'owner'+str(c):profile['owner']==c for c in range(16)})
                    f=out/'retained'/panel/name;f.mkdir(parents=True);write(f/'arrays.json',bundle(f/'arrays.npz',values))
                    turnover[panel][name]=dict(arrays=bind(f/'arrays.json'),cohorts={cohort:{k:quantiles(v[mask]) for k,v in values.items()} for cohort,mask in masks.items()},scope='Named whole-scene stable-ID top15 set turnover; no mixed reference coordinates. Fixed/selected comparison uses its actual selected scene, not an interpolated map. Fractional tied-neighbor quality remains in original profiles.')
                fixed=maps[bank+'-fixed'];chosen=maps[bank+'-MLP'];point_quality[panel][bank]=dict(registry_m0_B15=float(fixed['recall'][:,0].mean()),input_selected_B15=float(chosen['recall'][:,0].mean()),source15_excluded_fraction=float(fixed['excluded_mass'].mean()),scope='Original query-owner point entry; aggregate m0 versus actual point selection. Rectangle-entry quality is not imputed from point results.')
        write(out/'result.json',dict(status='complete',result=dict(region_cases=cases,region_summaries=summaries,validity=checks,discrete_switch_validation=switches,neighbor_turnover=turnover,point_entry_quality=point_quality,tree=projection['tree'],scientific=spec['scientific'],
            membership=dict(per_record_named_views=3,same_owner_shared_ID_fraction=1.,different_owner_shared_ID_fraction=0.,root_available_before_detail_ineligibility=True,scope='Exact owner partition and all three named views retain all owner IDs. Across-owner destination ineligible; unrelated root2D/detail3D and sibling-coordinate displacement N/A. No smooth transition or learned frame transport.'),
            rectangle_roster=dict(centers='8 by8 regular grid over trainingG1st–99th percentile root extents',full_width_fractions=[1/64,1/16,1/4,1],rows=256,lower=lower.tolist(),upper=upper.tolist(),timing='Materialized after head outcomes from fixed training overview only; descriptive original navigation question, no new discovery gate.'),
            scope='Original registry-only region entry with full owner payloads, point/membership validation and same-owner discrete view changes. Complete fixed256rectangle roster, both I/D fixed defaults and original65K/262K reference tiers. A finite deterministic rectangle audit, not a guarantee over every finite input or browser/network latency.'),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
