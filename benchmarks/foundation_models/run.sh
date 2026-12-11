#!/bin/sh
# Run one model on one suite until every case is written. pilot.py stops itself
# with exit code 3 above its memory limit; each new run continues after the
# last case written, with the memory of a new process.
#
#   ./run.sh <python> <model_id> <static|fresh> [--exog]
# macOS removes DYLD_LIBRARY_PATH from the environment of /bin/sh, and without
# it LightGBM and torch load two copies of libomp and the process crashes.
if [ -n "$SKFORECAST_DYLD_LIBRARY_PATH" ]; then
    export DYLD_LIBRARY_PATH="$SKFORECAST_DYLD_LIBRARY_PATH"
fi
python="$1"; model="$2"; suite="$3"; extra="$4"
log="logs/${suite}_$(echo "$model" | tr '/' '_')${extra}.log"
mkdir -p logs
tries=0
while [ $tries -lt 12 ]; do
    "$python" pilot.py --model "$model" --suite "$suite" $extra >> "$log" 2>&1
    code=$?
    [ $code -ne 3 ] && break
    tries=$((tries + 1))
done
echo "done $model $suite $extra exit=$code runs=$((tries + 1))"
