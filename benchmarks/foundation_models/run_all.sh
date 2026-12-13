#!/bin/sh
# Run every model of models.tsv (environment and model_id), one after another,
# on one suite. The arguments after the suite go to benchmark.py.
#
#   ./run_all.sh static
#   ./run_all.sh static --context 2048
#   ./run_all.sh static --exog
#   ./run_all.sh fresh
cd "$(dirname "$0")" || exit 1
suite="$1"; shift
while IFS="$(printf '\t')" read -r env model; do
    [ -z "$env" ] && continue
    ./run.sh "envs/$env/bin/python" "$model" "$suite" "$@"
done < models.tsv
