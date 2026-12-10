#!/bin/zsh
# table_time.py on Metal, one process each: layouts, copy against table (both residency modes).
cd /private/tmp/claude-732724263/s/603898805208/scratchpad
W=~/Work/tack/tack-box-set-table/packages
export PYTHONPATH=$W/tack-core/src:$W/tack-dataset/src:/usr/local/scratch/builds/VTK/tack-dev/lib/python3.13/site-packages
export TACK_TIME_DEVICE=metal TACK_TABLES_IN_PLACE=1
for c in joined:0:use separate:0:use separate:1:use separate:1:set fab:0:use fab:1:use fab:1:set; do
  a=(${(s.:.)c})
  echo "load $(sysctl -n vm.loadavg)"
  TACK_METAL_INDIRECT=${a[3]} ~/Work/uv-venvs/3.13/bin/python table_time.py ${a[1]} ${a[2]} 2>&1 | tail -14
done
echo ALL DONE
