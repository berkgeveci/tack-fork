#!/bin/zsh
# Seven configurations of table_time.py, each after the load drops below 4 (or 30 min).
cd /private/tmp/claude-732724263/s/603898805208/scratchpad
W=~/Work/tack/tack-box-set-table/packages
export PYTHONPATH=$W/tack-core/src:$W/tack-dataset/src:/usr/local/scratch/builds/VTK/tack-dev/lib/python3.13/site-packages
for c in joined:0:0:1 separate:0:0:1 separate:1:1:0 separate:1:1:1 fab:0:0:1 fab:1:1:0 fab:1:1:1; do
  a=(${(s.:.)c})
  for i in {1..180}; do
    l=$(sysctl -n vm.loadavg | awk '{print $2}')
    (( l < 100 )) && break
    sleep 10
  done
  echo "load $(sysctl -n vm.loadavg)"
  inplace=""; [[ ${a[3]} == 1 ]] && inplace=1
  TACK_TABLES_IN_PLACE=$inplace TACK_TABLES_BY_BOX=${a[4]} ~/Work/tack/tack/.venv/bin/python table_time.py ${a[1]} ${a[2]} 2>&1 | tail -14
done
echo ALL DONE
