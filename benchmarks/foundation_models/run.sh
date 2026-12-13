#!/bin/sh
# Run one model on one suite until every case is written or skipped.
# benchmark.py stops itself above its memory limit or when a case fails (exit
# code 3) and when a case takes too long (exit code 4); each new run continues
# after the last case written, with the memory of a new process.
#
#   ./run.sh <python> <model_id> <static|fresh> [--exog] [--context 2048]
python="$1"; model="$2"; suite="$3"; shift 3
log="logs/${suite}_$(echo "$model $*" | tr '/ ' '__').log"
mkdir -p logs
tries=0
while [ $tries -lt 100 ]; do
    "$python" benchmark.py --model "$model" --suite "$suite" "$@" >> "$log" 2>&1
    code=$?
    [ $code -ne 3 ] && [ $code -ne 4 ] && break
    tries=$((tries + 1))
done
echo "done $model $suite $* exit=$code runs=$((tries + 1))"
