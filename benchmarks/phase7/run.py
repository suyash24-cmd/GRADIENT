"""Launch and resume serial, pinned fresh-process benchmarks from outside the checkout."""
import argparse
from hashlib import sha256
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent


def signature(phase, cpu, workers):
    """Fingerprint measured code and interpreter distributions before resuming."""
    probe = """
import hashlib, importlib.metadata as md, json, sys
from pathlib import Path
label = sys.argv[1]
info = {"python": sys.version, "numpy": md.version("numpy")}
if label == "torch":
    info["torch"] = md.version("torch")
elif label in ("a7","a8"):
    dist = md.distribution("GRADIENT")
    info["gradient"] = dist.version
    info["runtime"] = {str(p): hashlib.sha256(Path(dist.locate_file(p)).read_bytes()).hexdigest()
                       for p in dist.files if str(p).startswith("gradient/") and str(p).endswith(".py")}
print(json.dumps(info))
"""
    labels = ("a7","numpy","torch") if phase=="baseline" else ("a7","a8")
    versions = {k:json.loads(subprocess.check_output([str(workers[k].absolute()),"-I","-c",probe,k],text=True))
                for k in labels}
    sources = {n:sha256((HERE/n).read_bytes()).hexdigest() for n in
               ("run.py","worker.py","workload.py","diagnostics.py")}
    return dict(cpu=cpu, sources=sources, environments=versions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("baseline","candidate","confirm"))
    for item in ("a7","torch","output"):
        parser.add_argument("--"+item, required=True, type=Path)
    parser.add_argument("--a8", type=Path)
    parser.add_argument("--cpu", type=int, default=2)
    args = parser.parse_args()
    out = args.output.absolute()
    out.mkdir(parents=True, exist_ok=True)
    workers = {"a7":args.a7,"numpy":args.a7,"torch":args.torch,"a8":args.a8}
    if args.phase != "baseline" and args.a8 is None:
        parser.error("candidate requires --a8")
    provenance = out/(args.phase+"-protocol.json")
    config = signature(args.phase, args.cpu, workers)
    if provenance.exists():
        if json.loads(provenance.read_text()) != config:
            raise ValueError("runtime or benchmark configuration changed; use a new results directory")
    else:
        if any(out.glob({"baseline":"timing-","candidate":"pair-","confirm":"focus-"}[args.phase]+"*.json")):
            raise ValueError("existing measurements lack a matching protocol record")
        provenance.write_text(json.dumps(config,indent=2)+"\n")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONNOUSERSITE="1", PYTHONHASHSEED="0")
    env.pop("PYTHONPATH", None)
    def job(group, label, rep, scenario="-"):
        name = f"{group}-{label}-{scenario}-{rep}"
        path = out/(name+".json")
        if path.exists():
            return
        backend = "gradient" if label in ("a7","a8") else label
        cmd = ["taskset","-c",str(args.cpu),str(workers[label].absolute()),str(HERE/"worker.py"),
               "--group",group,"--label",label,"--backend",backend,"--scenario",scenario,
               "--rep",str(rep),"--output",str(out)]
        start = datetime.now(timezone.utc).isoformat()
        tick = perf_counter_ns()
        proc = subprocess.run(cmd, cwd=tempfile.gettempdir(), env=env, capture_output=True, text=True)
        event = dict(job=name, command=cmd, start=start, elapsed_ns=perf_counter_ns()-tick, exit=proc.returncode)
        with (out/"execution-order.jsonl").open("a") as f:
            f.write(json.dumps(event)+"\n")
        if proc.returncode:
            (out/(name+".error")).write_text(proc.stderr)
            raise RuntimeError(f"{name}: {proc.stderr[-1800:]}")
        result = json.loads(proc.stdout)
        result.update(group=group,label=label,rep=rep,scenario=scenario)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
        tmp.replace(path)
        print(name, flush=True)
    for rep in range(5):
        if args.phase=="baseline":
            order = ["a7","numpy","torch"]
            order = order[rep%3:] + order[:rep%3]
            for label in order:
                job("timing",label,rep)
        else:
            for label in (["a7","a8"] if rep%2==0 else ["a8","a7"]):
                job("focus" if args.phase=="confirm" else "pair",label,rep)
    if args.phase=="confirm":
        return
    for rep in range(5):
        labels = (["a7","numpy","torch"] if args.phase=="baseline" else ["a8"])
        if rep%2:
            labels.reverse()
        for mode in ("inputs","inference","one","1000"):
            for label in labels:
                if label!="numpy" or mode in ("inputs","inference"):
                    job("memory",label,rep,mode)
        for label in (["a7"] if args.phase=="baseline" else ["a8"]):
            job("allocation",label,rep)
    if args.phase=="baseline":
        job("profile","a7",0)
        for rep in range(5):
            job("diagnostic","a7",rep)


if __name__=="__main__":
    main()
