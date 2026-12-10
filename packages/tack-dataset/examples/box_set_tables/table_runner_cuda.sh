#!/bin/bash
# table_time.py on CUDA (mustafar), one process each: layouts, copy against table.
cd /data/tack/box-set-table/packages/tack-dataset/examples/box_set_tables
W=/data/tack/box-set-table/packages
export PYTHONPATH=$W/tack-core/src:$W/tack-dataset/src
export TACK_TIME_DEVICE=cuda TACK_TABLES_IN_PLACE=1
export AMREX_READER=/data/demos/src/amrex-reader AMRWIND_PLOT=/data/demos/data/amrwind/plt255900
for c in joined:0 separate:0 separate:1 fab:0 fab:1; do
  echo "load $(cat /proc/loadavg | cut -d' ' -f1-3); gpu $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
  /data/demos/venv/bin/python table_time.py ${c%:*} ${c#*:} 2>&1 | tail -14
done
echo ALL DONE
