"""One process, one backend and replicate. Launched with thread limits by run.py."""
import argparse
import cProfile
import ctypes
import gc
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import platform
import pstats
import resource
import sys
from time import perf_counter_ns
import tracemalloc
import weakref

import numpy as np
from workload import SEED, Work, cases


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def metadata(backend):
    from importlib.metadata import version
    info = dict(seed=SEED, pid=os.getpid(), executable=sys.executable, python=platform.python_version(),
                numpy=np.__version__, numpy_build=np.show_config(mode="dicts"), affinity=sorted(os.sched_getaffinity(0)),
                platform=platform.platform(), os_release=read("/etc/os-release"), kernel=platform.release(),
                cpu=next((x.split(":",1)[-1].strip() for x in (read("/proc/cpuinfo") or "").splitlines()
                          if x.startswith("model name")), None),
                mem_total=(read("/proc/meminfo") or "").splitlines()[:1],
                governor=read("/sys/devices/system/cpu/cpu2/cpufreq/scaling_governor"),
                power={p.parent.name:read(p) for p in Path("/sys/class/power_supply").glob("*/online")},
                thread_env={k:os.getenv(k) for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")})
    for path in (Path(np.__file__).resolve().parent.parent / "numpy.libs").glob("*openblas*.so*"):
        func = getattr(ctypes.CDLL(str(path)), "scipy_openblas_get_num_threads64_", None)
        if func:
            info["numpy_threads"] = func()
            assert info["numpy_threads"] == 1
    if backend == "torch":
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        info.update(torch=torch.__version__, torch_threads=torch.get_num_threads(),
                    torch_interop=torch.get_num_interop_threads(), torch_build=torch.__config__.show())
        assert info["torch_threads"] == info["torch_interop"] == 1
    if backend == "gradient":
        import gradient
        info.update(gradient=version("GRADIENT"), gradient_location=gradient.__file__)
        assert "site-packages" in Path(gradient.__file__).parts
    return info


def loops_for(name, mode):
    if name.startswith("mlp") or name in ("large","mm256","mm256T"):
        return 1
    if name in ("add","asym","asymT","mm64","mm64T"):
        return 32 if mode in ("inference","tracked") else 8
    return 8 if mode in ("inference","tracked") else 4


def measure(bank, mode):
    if mode in ("inference","tracked"):
        start = perf_counter_ns()
        values = [w.forward() for w in bank]
        return perf_counter_ns() - start
    if mode == "step":
        start = perf_counter_ns()
        bank[0].step()
        return perf_counter_ns() - start
    for w in bank:
        w.clear()
    if mode == "backward":
        graphs = [w.objective(w.forward()) for w in bank]
        start = perf_counter_ns()
        for w, y in zip(bank, graphs):
            w.backward(y)
    else:
        start = perf_counter_ns()
        for w in bank:
            w.backward(w.objective(w.forward()))
    return perf_counter_ns() - start


def check(args, name, dtype, observed, tag):
    directory = args.output/"validation"
    directory.mkdir(exist_ok=True)
    ref = directory / f"{name}-{dtype}-{tag}.npz"
    if args.label == "a7" and args.group == "timing" and args.rep == 0:
        np.savez(ref, **observed)
    errors = {}
    with np.load(ref, allow_pickle=False) as saved:
        assert set(observed) == ({"forward"} if args.backend == "numpy" else set(saved))
        for key, actual in observed.items():
            expected = saved[key]
            assert actual.shape == expected.shape and actual.dtype == expected.dtype and np.isfinite(actual).all()
            atol, rtol = (2e-5,2e-4) if dtype == "float32" else (1e-10,1e-8)
            np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
            errors[key] = float(np.max(np.abs(actual-expected)))
    return errors


def timing(args, selected=None):
    records = []
    selected = list(cases() if selected is None else selected)
    if args.rep % 2:
        selected.reverse()
    for name, dtype in selected:
        w = Work(args.backend, name, dtype)
        initial = check(args, name, dtype, w.observed(), "initial")
        modes = ["inference"]
        if args.backend != "numpy":
            modes += ["tracked","backward", "step" if w.is_mlp else "combined"]
        for mode in modes:
            loops = loops_for(name, mode)
            if mode == "step":
                w.optimizer()
            bank = [w] + [Work(args.backend, name, dtype) for _ in range(loops-1)]
            from contextlib import nullcontext
            with w.inference() if mode == "inference" else nullcontext():
                samples = [measure(bank, mode) for _ in range(25)]
            record = dict(case=name, dtype=dtype, mode=mode, loops=loops, warmups_ns=samples[:5],
                          samples_ns=samples[5:], validation=initial, batch=w.batch,
                          shapes=[v.shape for v in w.arrays], strides=[v.strides for v in w.arrays])
            if mode == "step":
                weights = {f"w{i}":w.export(p) for i,p in enumerate(w.params)}
                weights["logits"] = w.export(w.forward())
                record["after_25_steps"] = check(args, name, dtype, weights, "trained")
            records.append(record)
    return records


def rss():
    status = (read("/proc/self/status") or "").splitlines()
    return next((int(s.split()[1])*1024 for s in status if s.startswith("VmRSS:")), None)


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def persistent(w):
    if w.backend == "numpy":
        return dict(parameters=sum(a.nbytes for a in w.params), gradients=0, state=0)
    if w.backend == "gradient":
        state = [v for s in getattr(getattr(w,"opt",None), "_state", {}).values()
                 for v in s.values() if isinstance(v, np.ndarray)]
        arrays = [[p._data for p in w.params], [p._grad for p in w.params if p._grad is not None], state]
        def storage(v):
            while isinstance(v.base, np.ndarray):
                v = v.base
            return id(v), v.nbytes
    else:
        states = getattr(getattr(w,"opt",None), "state", {})
        arrays = [w.params, [p.grad for p in w.params if p.grad is not None], [v for s in states.values() for v in s.values()]]
        def storage(v):
            mem = v.untyped_storage()
            return mem.data_ptr(), mem.nbytes()
    seen, totals = set(), {}
    for name, group in zip(("parameters","gradients","state"), arrays):
        totals[name] = 0
        for v in group:
            identity, n = storage(v)
            if identity not in seen:
                seen.add(identity)
                totals[name] += n
    return totals


def memory(args):
    mode = args.scenario
    w = Work(args.backend, "mlp32", "float32", inputs_only=mode=="inputs")
    if mode in ("one","1000"):
        w.optimizer()
    record = dict(scenario=mode, setup_peak=peak(), trace=[[0,rss()]], live_operations=None)
    if mode == "inputs":
        record.update(peak_rss=peak(), persistent=dict(parameters=0, gradients=0, state=0))
        return record
    refs = []
    if mode == "inference":
        with w.inference():
            scores = w.forward()
            refs.append(weakref.ref(scores))
            del scores
    else:
        length = 1000 if mode=="1000" else 1
        for i in range(1,length+1):
            w.opt.zero_grad()
            scores = w.forward()
            loss = w.objective(scores)
            if i == length:
                refs = [weakref.ref(scores), weakref.ref(loss)]
                if args.backend == "gradient":
                    from gradient.autograd import _postorder
                    refs = [weakref.ref(n) for n in _postorder(loss) if not n.is_leaf]
            loss.backward()
            w.opt.step()
            del loss, scores
            if i in (1,10) or i % 100 == 0:
                record["trace"].append([i,rss()])
    record["peak_rss"] = peak()
    gc.collect()
    record.update(after_gc=rss(), refs_checked=len(refs), refs_alive=sum(r() is not None for r in refs),
                  persistent=persistent(w))
    if args.backend == "gradient":
        from gradient.autograd import Operation
        record["live_operations"] = sum(type(obj) is Operation for obj in gc.get_objects())
        assert record["live_operations"] == 0
    assert record["refs_alive"] == 0
    return record


def profile(args):
    cases_profile = {}
    for case in ("chain","large","mlp32"):
        w = Work("gradient",case,"float32")
        if w.is_mlp:
            w.optimizer()
        def operation():
            if w.is_mlp:
                w.step()
            else:
                w.clear()
                w.backward(w.objective(w.forward()))
        profiler = cProfile.Profile()
        operation()
        profiler.enable()
        for _ in range(8 if case=="large" else 100):
            operation()
        profiler.disable()
        buf = io.StringIO()
        pstats.Stats(profiler,stream=buf).strip_dirs().sort_stats("cumulative").print_stats(25)
        cases_profile[case] = buf.getvalue()
    return cases_profile


def allocation(args):
    w = Work("gradient","large","float32")
    y = w.forward()
    before = peak()
    tracemalloc.start()
    w.backward(y)
    traced = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return dict(before_peak=before, peak_rss=peak(), traced_peak=traced)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("group","label","backend","scenario"):
        p.add_argument("--"+k, required=True)
    p.add_argument("--rep", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    meta = metadata(args.backend)
    expected = {"a7":"0.1.0a7","a8":"0.1.0a8"}
    if args.label in expected:
        assert meta["gradient"] == expected[args.label]
    action = {"timing":timing,"pair":timing,"memory":memory,"profile":profile,"allocation":allocation}
    if args.group == "focus":
        data = timing(args, [("asym","float32"), ("mm256","float32"), ("mm256","float64"),
                             ("multiply_sum","float32")])
    elif args.group == "diagnostic":
        from diagnostics import diagnostics
        data = diagnostics()
    else:
        data = action[args.group](args)
    print(json.dumps(dict(meta=meta, data=data), allow_nan=False))
