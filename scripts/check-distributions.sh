#!/usr/bin/env bash
# Verify the submission, from a temporary directory outside the checkout.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
cd "$temp"
for kind in whl tar.gz; do
  "${PYTHON:-python3}" -m venv "$temp/env-$kind"
  py="$temp/env-$kind/bin/python"
  package="$root/dist/gradient-0.1.0rc2.tar.gz"
  if [[ $kind == whl ]]; then package="$root/dist/gradient-0.1.0rc2-py3-none-any.whl"; fi
  "$py" -m pip install "$package" pytest==9.2.0
  "$py" -m pip check
  "$py" -I - <<'PY'
from importlib.metadata import version
from pathlib import Path
import sysconfig
import gradient
assert Path(gradient.__file__).resolve().is_relative_to(Path(sysconfig.get_path("purelib")).resolve())
assert version("GRADIENT") == "0.1.0rc2"
print("Installed", version("GRADIENT"), "from candidate distribution")
PY
  if [[ $kind == whl ]]; then
    "$py" -I -m pytest -q -p no:cacheprovider --import-mode=importlib "$root/tests/core"
    "$py" -I -m doctest -v "$root/docs/architecture.md" | tail -4
    cp -r "$root/studio" .
    "$py" -m pytest -q -p no:cacheprovider studio/tests
    "$py" -I - "$root/README.md" <<'PY'
import re, sys
from pathlib import Path
for block in re.findall(r"```python\n(.*?)```",Path(sys.argv[1]).read_text(),re.S):
    exec(block,{})
PY
  fi
  for demo in tensor_foundation autograd linear_loss train resume; do "$py" -I "$root/examples/$demo.py"; done
done
