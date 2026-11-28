#!/bin/bash
# Forecast W4 from the first 5% of updates; stop the unit if the full fit would pass the limit (default 6 GPU-stage hours).
inv=$1; unit=${2:-ruler-w4-openalex}; limit=${3:-21600}
start=$(systemctl --user show $unit -p ExecMainStartTimestampMonotonic --value)
while systemctl --user is-active -q $unit; do
  lines=$(journalctl --user _SYSTEMD_INVOCATION_ID=$inv -o short-unix --no-pager | grep -E "update +[0-9]+/650874")
  last=$(echo "$lines" | tail -1)
  u=$(echo "$last" | grep -oE "update +[0-9]+" | grep -oE "[0-9]+")
  if [ -n "$u" ] && [ "$u" -ge 32544 ]; then
    first=$(echo "$lines" | head -1)
    t1=$(echo "$first" | cut -d' ' -f1); u1=$(echo "$first" | grep -oE "update +[0-9]+" | grep -oE "[0-9]+")
    t2=$(echo "$last" | cut -d' ' -f1)
    now=$(date +%s.%N); up=$(awk -v s=$start 'BEGIN{print s/1e6}'); boot=$(awk '{print $1}' /proc/uptime)
    elapsed=$(awk -v n=$boot -v s=$up 'BEGIN{print n-s}')
    fc=$(awk -v t1=$t1 -v t2=$t2 -v u1=$u1 -v u2=$u -v el=$elapsed 'BEGIN{r=(u2-u1)/(t2-t1); print el + (650874-u2)/r + 600, r}')
    total=${fc% *}; rate=${fc#* }
    echo "W4 at update $u: $rate upd/s, elapsed $elapsed s, forecast total $total s ($(awk -v t=$total 'BEGIN{printf "%.2f", t/3600}') h) at $(TZ=America/New_York date)"
    if awk -v t=$total -v l=$limit 'BEGIN{exit !(t>l)}'; then
      echo "forecast exceeds $limit s; stopping"; systemctl --user stop $unit; sleep 5
      journalctl --user _SYSTEMD_INVOCATION_ID=$inv --no-pager | grep -E "stopped early|Traceback" | tail -2 | cut -c30-200
    else echo "forecast within $limit s; continuing"; fi
    exit 0
  fi
  sleep 30
done
echo "unit ended before 5%"; journalctl --user _SYSTEMD_INVOCATION_ID=$inv --no-pager | tail -8 | cut -c30-230
