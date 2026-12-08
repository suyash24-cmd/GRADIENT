"""Export public source and evidence without changing the original experiment files."""
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import tarfile

BASE = "gradient-0.1.0rc2"
DIST = Path("dist")

def digest(data):
    return sha256(data).hexdigest()

def archive(label, entries):
    path = DIST / f"{BASE}-{label}.tar.gz"
    with path.open("wb") as raw, gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as gz:
        with tarfile.open(fileobj=gz,mode="w",format=tarfile.USTAR_FORMAT) as tar:
            for name, (data,mode) in sorted(entries.items()):
                member = tarfile.TarInfo(f"{BASE}/{name}")
                member.mode = mode
                member.size = len(data)
                tar.addfile(member,io.BytesIO(data))
    with tarfile.open(path) as tar:
        assert len(tar.getmembers()) == len(entries)
        for name,(data,_) in entries.items():
            assert tar.extractfile(f"{BASE}/{name}").read()==data, name
    print(label,len(entries),"verified members")
    return path

def main():
    files = subprocess.check_output(["git","ls-files","-co","--exclude-standard","-z"])
    sources = [Path(p.decode()) for p in files.split(b"\0") if p]
    src = archive("source",{str(p):(p.read_bytes(),0o755 if p.stat().st_mode & 0o100 else 0o644) for p in sources})
    evidence = {}
    changes = {}
    selected = {Path("artifacts/phase5/cache/uci.zip"),Path("artifacts/phase9/browser/smoke.json")}
    for phase in (5,6,7):
        directory = Path(f"artifacts/phase{phase}/results")
        for p in directory.rglob("*"):
            if p.is_file() and p.suffix in {".json",".jsonl",".npz",".svg",".csv",".txt"}:
                selected.add(p)
    selected.update(Path("artifacts/phase9/browser/screens").glob("*.png"))
    for p in sorted(selected):
        data = p.read_bytes()
        public = data
        if p.suffix not in {".zip",".npz",".png"}:
            public = data.replace(str(Path.home()).encode(),b"<HOME>")
        if public!=data:
            changes[str(p)] = dict(original=digest(data),exported=digest(public))
        evidence[str(p)] = (public,0o644)
    evidence["artifacts/phase9/path-redactions.json"] = (json.dumps(changes,indent=2).encode(),0o644)
    ev = archive("evidence",evidence)
    report = DIST / f"{BASE}-verification.md"
    report.write_bytes(Path("docs/release/verification.md").read_bytes())
    notes = DIST / f"{BASE}-release-notes.md"
    notes.write_bytes(Path("docs/release/rc2.md").read_bytes())
    products = [DIST/f"{BASE}-py3-none-any.whl",DIST/f"{BASE}.tar.gz",src,ev,report,notes]
    (DIST/f"{BASE}-SHA256SUMS").write_text("".join(f"{digest(p.read_bytes())}  {p.name}\n" for p in products))

if __name__=="__main__":
    main()
