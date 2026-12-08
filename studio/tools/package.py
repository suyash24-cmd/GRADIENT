"""Seal the source, Studio assets, verification logs and their historical inputs."""
from gzip import GzipFile
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

from studio.services import asset
from studio.tools.prepare import ROOT

def main():
    base = "gradient-studio-phase8"
    files = {Path(p.decode()) for p in subprocess.check_output(
        ["git","ls-files","-co","--exclude-standard","-z"], cwd=ROOT).split(b"\0") if p}
    for name in ("benchmarks.json", "optimizers.json"):
        files.update(map(Path, asset(name)["sources"]))
    extras = ["dist/gradient-0.1.0a8-py3-none-any.whl", "artifacts/phase5/cache/uci.zip",
              "artifacts/phase5/results/digits-mlp/results.json", "artifacts/phase5/results/digits-mlp/history.csv",
              "artifacts/phase6/results/digits-epoch-1.npz"]
    extras += ["artifacts/phase6/results/"+n+".svg" for n in ("shared-scalar","branched-tensor","mlp-loss")]
    extras += ["artifacts/phase8/"+n for n in ("assets.log","tests.log","browser.json","provenance.log","startup.log")]
    files.update(map(Path, extras))
    if any(not (ROOT/p).is_file() or (ROOT/p).is_symlink() for p in files):
        raise ValueError("Expected ordinary source and evidence files.")
    dest=ROOT/"dist"/(base+"-source.tar.gz")
    with dest.open("wb") as raw, GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as gz:
        with tarfile.open(fileobj=gz,mode="w",format=tarfile.USTAR_FORMAT) as tar:
            for p in sorted(files):
                path=ROOT/p
                payload=path.read_bytes()
                member=tarfile.TarInfo(base+"/"+p.as_posix())
                member.size=len(payload)
                member.mode=0o755 if path.stat().st_mode & 0o100 else 0o644
                tar.addfile(member,BytesIO(payload))
    with tarfile.open(dest) as archive:
        assert set(archive.getnames()) == {base+"/"+p.as_posix() for p in files}
        assert len(archive.getmembers()) == len(files)
        for p in files:
            assert archive.extractfile(base+"/"+str(p)).read()==(ROOT/p).read_bytes(), p
        with TemporaryDirectory() as tmp:
            archive.extractall(tmp,filter="data")
            extracted=Path(tmp)/base
            import sys
            subprocess.run([sys.executable,"-m","studio.tools.verify_records"],cwd=extracted,check=True)
            subprocess.run(["sha256sum","--check","--status","SHA256SUMS"],cwd=extracted/"studio/assets",check=True)
            subprocess.run(["./studio/run","--help"],env=None,cwd=extracted,check=True,stdout=subprocess.DEVNULL)
    manifest=ROOT/"dist"/(base+"-SHA256SUMS")
    manifest.write_text(f"{sha256(dest.read_bytes()).hexdigest()}  {dest.name}\n")
    print(f"{len(files)} archive members verified; extracted provenance, asset digests and launcher passed")
    print(manifest.read_text(),end="")

if __name__=="__main__":
    main()
