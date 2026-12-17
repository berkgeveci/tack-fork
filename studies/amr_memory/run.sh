#!/bin/bash
# run.sh FILTER...: each filter in its own 4-rank process; JSON lines into results.jsonl.
S=$(cd "$(dirname "$0")" && pwd)
W=${W:-$HOME/Work/tack/tack-amrmem}
export PYTHONPATH=$W/packages/tack-core/src:$W/packages/tack-dataset/src TACK_CACHE=off TACK_CPU_THREADS=2
for f in "$@"; do
  timeout 1500 mpiexec --bind-to none -n 4 -x TACK_CPU_THREADS -x PYTHONPATH -x TACK_CACHE \
      $HOME/Work/tack/tack/.venv/bin/python $S/audit.py $f > $S/log_$f.txt 2>&1
  code=$?
  line=$(grep '^{"filter"' $S/log_$f.txt)
  if [ -n "$line" ]; then echo "$line" >> $S/results.jsonl; else echo "{\"filter\": \"$f\", \"exit\": $code}" >> $S/results.jsonl; fi
  echo "$f done ($code)" >> $S/progress.txt
done
echo "ALL DONE" >> $S/progress.txt
