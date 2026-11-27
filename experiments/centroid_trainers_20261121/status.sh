#!/bin/bash
O=/data2/latent-basemap-research/centroid-trainers-20261121
python3 -c "
import json
for l in open('$O/timing.jsonl'):
    r=json.loads(l); print(r['space'],r['k'],r['tag'],r['seed'],'V' if r['valid'] else 'x',round(r.get('train_wall_s') or -1,2),r.get('train_cpu_s'),'L',r['load1_start'],'oth',r['others_cores_60s_max'],'thr',r['busy_threads_median'],'anon',r['peak_tree_rss_anon_gib'],'wait',r['waited_for_quiet_s'])
" | tail -${1:-8}
tail -1 $O/logs/load.log
