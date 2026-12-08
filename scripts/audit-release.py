"""Scan reachable history and the proposed public file list. Report locations, never values."""
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

def git(*args):
    return subprocess.check_output(["git", *args])

files = [Path(p.decode()) for p in git("ls-files","-co","--exclude-standard","-z").split(b"\0") if p]
checks = {
    "private key": rb"-----BEGIN (?:RSA |DSA |EC |OPENSSH |PGP )?PRIVATE KEY",
    "token": rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|(?:AKIA|ASIA)[A-Z0-9]{16}|sk-[A-Za-z0-9_-]{32,}|xox[baprs]-[A-Za-z0-9-]{20,})",
    "credential assignment": rb"(?im)^\s*(?:password|passwd|secret_key|api_key|access_token)\s*[:=]\s*[\"'][^\"'\s]{8,}[\"']",
    "credential in URL": rb"https?://[^ /:\n]+:[^@/\s]+@",
    "personal path": rb"(?:/(?:home|Users)/[^/\s]+/|[A-Z]:\\Users\\[^\\\s]+\\)",
}
hits=set()
def scan(label,data):
    if data.startswith(b"PK\x03\x04"):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for name in z.namelist():
                scan(label+"!"+name,z.read(name))
    if b"\0" in data[:8192]:
        return
    for check,pattern in checks.items():
        if re.search(pattern,data): hits.add((label,check))

history=0
for line in git("rev-list","--objects","--all").decode().splitlines():
    oid,_,name=line.partition(" ")
    if git("cat-file","-t",oid).strip() == b"blob":
        scan("git:"+oid[:10]+" "+name,git("cat-file","blob",oid))
        history+=1
for p in files:
    scan(str(p),p.read_bytes())
    if set(p.parts)&{".venv","__pycache__",".aws",".git",".codex","artifacts","build","dist"}:
        hits.add((str(p),"excluded directory"))
authors=set(git("log","--all","--format=%ae%n%ce").decode().splitlines())
print(json.dumps(dict(reachable_blobs=history,commits=int(git("rev-list","--count","--all")),
    candidate_files=len(files),largest_files=[(str(p),p.stat().st_size) for p in sorted(files,key=lambda x:-x.stat().st_size)[:5]],
    non_noreply_git_addresses=sum(not e.endswith("users.noreply.github.com") for e in authors),findings=sorted(hits)),indent=2))
sys.exit(bool(hits))
