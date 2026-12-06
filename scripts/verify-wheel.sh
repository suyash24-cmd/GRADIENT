#!/usr/bin/env bash
# Build in isolation and test a clean install from outside the source tree.
set -eu
repo_root=$(cd "$(dirname "$0")/.." && pwd)
work_dir=$(mktemp -d)
trap 'rm -rf -- "$work_dir"' EXIT
cd "$work_dir"

"${PYTHON:-python3}" -m venv env
python_bin="$work_dir/env/bin/python"
"$python_bin" -m pip wheel --no-deps "$repo_root" --wheel-dir wheels
wheel=(wheels/*.whl)
"$python_bin" -m pip install "${wheel[0]}"
"$python_bin" -I - <<'PY'
import sysconfig
from pathlib import Path

import gradient

location = Path(gradient.__file__).resolve()
assert location.is_relative_to(Path(sysconfig.get_path("purelib")).resolve()), location
print("Installed GRADIENT:", location)
PY
"$python_bin" -m pip install 'pytest==9.2.0'
"$python_bin" -m pip check
"$python_bin" -I -m pytest -q --import-mode=importlib "$repo_root/tests/core"
"$python_bin" -I -m doctest "$repo_root/docs/architecture.md"
"$python_bin" -I "$repo_root/examples/tensor_foundation.py"
"$python_bin" -I "$repo_root/examples/autograd.py"
"$python_bin" -I "$repo_root/examples/linear_loss.py"
"$python_bin" -I "$repo_root/examples/train.py"
"$python_bin" -I "$repo_root/examples/resume.py"
mkdir -p "$repo_root/dist"
cp "${wheel[0]}" "$repo_root/dist/"
sha256sum "${wheel[0]}"
