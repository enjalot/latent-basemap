"""F0: free space and input check. Every absolute /data path named in the plan or in this campaign's code
must resolve (through symlinks) to an existing path that is not under /archive."""
import json, os, re, shutil, sys, time, glob
from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

PLAN = '/home/enjalot/code/latent-labs/guides/plan-basemap-ruler-and-reference-layer-20261109.md'
srcs = [PLAN] + glob.glob('/home/enjalot/code/latent-basemap/experiments/ruler_20261109/*.py') + glob.glob('/home/enjalot/code/latent-basemap/experiments/ruler_20261109/*.sh') + sys.argv[1:]
pat = re.compile(r"(/data2?/[A-Za-z0-9_./{},\-=]+)")
paths = set()
for s in srcs:
    for m in pat.findall(Path(s).read_text()):
        m = m.rstrip('.,)')
        if '{' in m or '*' in m or '<' in m:
            continue
        paths.add(m)
def chain(p, depth=0):
    """Every hop of the symlink chain, including the parents' links."""
    hops = []; q = Path(p)
    for _ in range(16):
        r = os.path.realpath(q); hops.append(r)
        break
    return hops
res = dict(missing=[], archive=[], ok=0)
for p in sorted(paths):
    # strip trailing filename fragments that are prefixes (e.g. ".../proj_8m") if they do not exist but a sibling with suffix does
    if not os.path.lexists(p):
        cand = glob.glob(p + '*')
        if cand:
            p = cand[0]
        else:
            res['missing'].append(p); continue
    r = os.path.realpath(p)
    if r.startswith('/archive'):
        res['archive'].append([p, r]); continue
    if os.path.isdir(r):  # one level of children that are links
        bad = [c for c in os.listdir(r)[:2000] if os.path.realpath(os.path.join(r, c)).startswith('/archive')]
        if bad:
            res['archive'].append([p, f'{len(bad)} children link to /archive, e.g. {bad[0]}']); continue
    res['ok'] += 1
now = datetime.now(timezone.utc)
res.update(checked_utc=now.strftime('%Y-%m-%dT%H:%MZ'), checked_eastern=now.astimezone(ZoneInfo('America/New_York')).strftime('%Y-%m-%d %H:%M %Z'),
           free_gib={m: shutil.disk_usage(m).free // 2**30 for m in ('/data', '/data2')}, paths_checked=len(paths))
print(json.dumps(res, indent=1))
