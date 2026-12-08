#!/usr/bin/env bash
# Build the sdist with a pinned backend, then build the wheel from that sdist.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$root/dist" "$tmp/src"
cp -r "$root/gradient" "$root"/{README.md,pyproject.toml,MANIFEST.in,NOTICE.md} "$tmp/src/"
if [[ -f "$root/LICENSE" ]]; then cp "$root/LICENSE" "$tmp/src/"; fi
"${PYTHON:-python3}" -m venv "$tmp/env"
py="$tmp/env/bin/python"
"$py" -m pip install 'setuptools==84.2.1'
cd "$tmp/src"
"$py" -I -c 'import sys; from setuptools.build_meta import build_sdist; print(build_sdist(sys.argv[1]))' "$root/dist"
"$py" -m pip wheel --no-deps --wheel-dir "$root/dist" "$root/dist/gradient-0.1.0rc2.tar.gz"
