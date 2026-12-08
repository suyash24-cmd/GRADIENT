#!/usr/bin/env bash
# Keep the accepted Phase 8 evidence intact. Write only to a new capture directory.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-artifacts/phase9/browser}
mkdir -p "$out/screens" "$out/frames"
: > "$out/startup.log"
./studio/run --port 0 > "$out/startup.log" 2>&1 &
server=$!
trap 'kill -TERM "$server" 2>/dev/null || true; wait "$server" || true' EXIT
for ((i=0;i<100;i++)); do
    if [[ -s "$out/startup.log" ]]; then break; fi
    sleep .05
done
url=$(sed -n 's/^GRADIENT Studio: //p' "$out/startup.log")
[[ "$url" = http://127.0.0.1:* ]]
GRADIENT_DEMO_DIR="$out/frames" node studio/tools/browser-smoke.mjs "$url" "$out/screens" | tee "$out/smoke.json"
