#!/bin/bash
# run.sh KIND: every filter on KIND, each in its own process, into results_KIND.jsonl.
S=$(cd "$(dirname "$0")" && pwd)
W=${W:-$HOME/Work/tack/tack-amrmem}
export PYTHONPATH=/usr/local/scratch/builds/VTK/tack-dev/lib/python3.13/site-packages:$W/packages/tack-core/src:$W/packages/tack-dataset/src
export TACK_CACHE=off TACK_CPU_THREADS=${TACK_CPU_THREADS:-3}
K=$1; shift
PY=$HOME/Work/tack/tack/.venv/bin/python
FILTERS=${*:-$($PY $S/audit.py $K list | tail -1)}
for f in $FILTERS; do
  timeout 1800 $PY $S/audit.py $K $f > $S/log_${K}_$f.txt 2>&1
  code=$?
  line=$(grep '^{"kind"' $S/log_${K}_$f.txt)
  if [ -n "$line" ]; then echo "$line" >> $S/results_$K.jsonl; else echo "{\"kind\": \"$K\", \"filter\": \"$f\", \"exit\": $code}" >> $S/results_$K.jsonl; fi
  echo "$f ($code)" >> $S/progress_$K.txt
done
echo "ALL DONE" >> $S/progress_$K.txt
