#!/usr/bin/env bash
# Offline optional full qualification with a fresh loopback server and real Chrome.
set -eu
cd "$(dirname "$0")/../.."
py=${PYTHON:-.venv/bin/python}
out=artifacts/phase8
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -m pytest -q studio/tests --tb=short > "$out/tests.log"
tail -1 "$out/tests.log"
./studio/run --port 0 > "$out/startup.log" 2>&1 &
server=$!
trap 'kill -TERM "$server" 2>/dev/null || true; wait "$server" || true' EXIT
for ((i=0;i<100;i++)); do
    if [[ -s "$out/startup.log" ]]; then break; fi
    sleep .05
done
url=$(sed -n 's/^GRADIENT Studio: //p' "$out/startup.log")
[[ "$url" = http://127.0.0.1:* ]]
node studio/tools/browser-smoke.mjs "$url" studio/screenshots > "$out/browser.json"
cat "$out/browser.json"
