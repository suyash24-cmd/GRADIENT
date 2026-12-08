"""Rebuild only historical data projections and check core/graph provenance."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from studio.services import ASSETS, asset, diagram
from studio.tools import prepare

root = ASSETS.parents[1]
with TemporaryDirectory() as tmp:
    prepare.ASSETS = Path(tmp)
    prepare.history()
    for name in ("benchmarks.json","optimizers.json"):
        expected = asset(name)
        assert (prepare.ASSETS/name).read_bytes() == (ASSETS/name).read_bytes()
        for p, value in expected["sources"].items():
            assert sha256((root/p).read_bytes()).hexdigest() == value, p
        print(name, len(expected["sources"]), "verified source records, projection identical")
for n in ("shared-scalar","branched-tensor","mlp-loss"):
    assert diagram(n)+"\n" == (root/"artifacts/phase6/results"/(n+".svg")).read_text()
print("3 graph exports match Phase 6")
wheel=root/"dist/gradient-0.1.0a8-py3-none-any.whl"
assert sha256(wheel.read_bytes()).hexdigest()=="e9654d6e48b8984c36509526d6509766c94e1496fb8657ecdd7a5291051280e8"
with ZipFile(wheel) as archive:
    modules=[n for n in archive.namelist() if n.endswith(".py")]
    assert set(modules)=={str(p.relative_to(root)) for p in (root/"gradient").rglob("*.py")}
    assert all(archive.read(n)==(root/n).read_bytes() for n in modules)
print(len(modules),"runtime modules match approved wheel")
