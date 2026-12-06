"""Run one predeclared experiment per process against an installed GRADIENT wheel."""

import argparse
import csv
import ctypes
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter

import numpy as np

from gradient import Tensor, data, nn, no_grad, optim

from datasets import HASHES, PROTOCOL, URL, build_model, digits, moons, split_indices


class GradientRun:
    def __init__(self, model, optimizer):
        self.model, self.optimizer = model, optimizer

    def train_batch(self, a, b, capture):
        self.optimizer.zero_grad()
        loss = nn.functional.cross_entropy(self.model(Tensor(a)), b)
        loss.backward()
        grad = np.concatenate([p.grad.ravel() for p in self.model.parameters()]) if capture else None
        self.optimizer.step()
        return loss.item(), grad

    def weights(self):
        return np.concatenate([p.numpy().ravel() for p in self.model.parameters()])

    def predict(self, a, b=None):
        with no_grad():
            logits = self.model(Tensor(a))
            loss = None if b is None else nn.functional.cross_entropy(logits, b).item()
            return logits.numpy(), loss


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def evaluate(engine, x, y, classes):
    confusion = np.zeros((classes, classes), np.int64)
    total = 0.
    for start in range(0, len(y), 512):
        b = y[start:start + 512]
        logits, loss = engine.predict(x[start:start + 512], b)
        if not np.isfinite(logits).all() or not np.isfinite(loss):
            raise FloatingPointError("nonfinite evaluation")
        total += loss * len(b)
        np.add.at(confusion, (b, logits.argmax(axis=1)), 1)
    return {"loss": total/len(y), "accuracy": float(confusion.trace()/len(y)),
            "confusion": confusion.tolist(), "per_class_accuracy": (confusion.diagonal()/confusion.sum(1)).tolist()}


def _optional_text(path):
    try:
        return Path(path).read_text().strip()
    except (OSError, UnicodeError):
        return ""


def environment(torch_run):
    cpu = next((line.split(":", 1)[1].strip() for line in _optional_text("/proc/cpuinfo").splitlines()
                if line.startswith("model name") and ":" in line), None)
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    info = {"python": platform.python_version(), "numpy": np.__version__, "gradient": version("GRADIENT"),
            "platform": platform.platform(), "cpu": cpu, "cpu_affinity": affinity,
            "ram": next(iter(_optional_text("/proc/meminfo").splitlines()), None),
            "power": {f.parent.name: val for f in Path("/sys/class/power_supply").glob("*/online")
                      if (val := _optional_text(f))},
            "governor": _optional_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") or None,
            "numpy_build": np.show_config(mode="dicts"), "argv": sys.argv, "executable": sys.executable,
            "thread_env": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}}
    libs = Path(np.__file__).resolve().parent.parent / "numpy.libs"
    for lib in libs.glob("*openblas*.so*"):
        try:
            query = getattr(ctypes.CDLL(str(lib)), "scipy_openblas_get_num_threads64_", None)
        except OSError:
            continue
        if query:
            info["numpy_blas_threads"] = query()
    if torch_run:
        import torch
        info.update(torch=torch.__version__, torch_threads=torch.get_num_threads(),
                    torch_interop=torch.get_num_interop_threads(), torch_build=torch.__config__.show())
    return info


def run(job, root, cache):
    dest = root / job
    dest.mkdir(parents=True, exist_ok=False)
    try:
        train(job, dest, cache)
    except Exception as exc:
        dump(dest / "failure.json", {"type": type(exc).__name__, "message": str(exc)})
        raise


def train(job, dest, cache):
    start = perf_counter()
    pr = PROTOCOL
    gen, split, init, order = [np.random.default_rng(s) for s in np.random.SeedSequence(pr["seed"]).spawn(4)]
    is_digits = job.startswith("digits")
    paired = job.startswith("pair")
    torch_run = job == "pair-torch"
    dtype = np.dtype(pr["paired_dtype"] if paired else "float32")
    if is_digits:
        x, y = digits(cache, "optdigits.tra")
        ids = split_indices(y, split, pr["digits"]["validation_fraction"])
        widths = [64, 10] if job == "digits-linear" else [64, 64, 10]
        epochs, cfg = pr["digits"]["epochs"], pr["digit_optimizer"]
    else:
        x, y = moons(gen, dtype)
        ids = split_indices(y, split, pr["moons"]["validation_fraction"], pr["moons"]["test_fraction"])
        widths = pr["moons"]["widths"]
        if job.startswith("study-"):
            epochs, cfg = pr["study_epochs"], pr["optimizers"][job.split("-")[1]]
        else:
            epochs = pr["paired_epochs"] if paired else pr["moons_primary_epochs"]
            cfg = pr["optimizers"]["adam"]
    np.savez_compressed(dest / "split.npz", **ids)
    train_idx, val_idx = ids["train"], ids["validation"]
    train_x, train_y = x[train_idx], y[train_idx]
    val_x, val_y = x[val_idx], y[val_idx]
    classes = widths[-1]
    majority = int(np.bincount(train_y, minlength=classes).argmax())
    model = build_model(widths, init, dtype)
    hyper = {k: v for k, v in cfg.items() if k != "class"}
    if torch_run:
        from torch_reference import TorchRun
        engine = TorchRun(model, widths, hyper, dtype)
    else:
        engine = GradientRun(model, getattr(optim, cfg["class"])(model.parameters(), **hyper))
    dump(dest / "environment.json", environment(torch_run))
    config = {"job": job, "widths": widths, "epochs": epochs, "optimizer": cfg, "dtype": dtype.name,
              "batch_size": pr["batch_size"], "seed": pr["seed"], "streams": pr["streams"],
              "train_n": len(train_idx), "validation_n": len(val_idx),
              "initial_weights_sha256": sha256(engine.weights().tobytes()).hexdigest(),
              "data_sha256": sha256(x.tobytes() + y.tobytes()).hexdigest(),
              "source": URL if is_digits else "generated moons in datasets.py",
              "official_hashes": HASHES if is_digits else None,
              "parameters": int(engine.weights().size), "majority_class": majority,
              "baseline_train": float(np.mean(train_y == majority)), "baseline_val": float(np.mean(val_y == majority))}
    dump(dest / "config.json", config)
    trace = {}
    if paired:
        trace["initial_logits"] = engine.predict(val_x)[0]
    initial = evaluate(engine, train_x, train_y, classes)
    initial_val = evaluate(engine, val_x, val_y, classes)
    train_seconds = 0.
    step = 0
    clock = perf_counter()
    with (dest / "history.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "online_loss", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
                         "epoch_train_seconds", "order_sha256"])
        writer.writerow([0, "", initial["loss"], initial["accuracy"], initial_val["loss"], initial_val["accuracy"], 0, ""])
        f.flush()
        for epoch in range(1, epochs + 1):
            consumed = 0
            weighted = 0.
            digest = sha256()
            tick = perf_counter()
            for batch_ids, labels in data.batches(train_idx, train_y, batch_size=pr["batch_size"], shuffle=True, rng=order):
                digest.update(batch_ids.tobytes())
                step += 1
                capture = paired and step <= 5
                loss, grad = engine.train_batch(x[batch_ids], labels, capture)
                if not np.isfinite(loss):
                    raise FloatingPointError(f"nonfinite loss at step {step}")
                if capture:
                    trace[f"loss_{step}"] = loss
                    trace[f"grad_{step}"] = grad
                    trace[f"weight_{step}"] = engine.weights()
                weighted += loss * len(labels)
                consumed += len(labels)
            elapsed = perf_counter() - tick
            if consumed != len(train_idx):
                raise RuntimeError("incomplete epoch")
            train_seconds += elapsed
            training = evaluate(engine, train_x, train_y, classes)
            valid = evaluate(engine, val_x, val_y, classes)
            writer.writerow([epoch, weighted/consumed, training["loss"], training["accuracy"],
                             valid["loss"], valid["accuracy"], elapsed, digest.hexdigest()])
            f.flush()
    epoch_wall = perf_counter() - clock
    if paired:
        trace["final_weights"] = engine.weights()
        np.savez_compressed(dest / "trace.npz", **trace)
    result = {"initial_train": initial, "initial_validation": initial_val, "final_train": training,
              "final_validation": valid, "steps": step, "training_seconds": train_seconds,
              "epochs_with_evaluation_seconds": epoch_wall}
    if job == "moons" or is_digits:
        test_x, test_y = digits(cache, "optdigits.tes") if is_digits else (x[ids["test"]], y[ids["test"]])
        result["test"] = evaluate(engine, test_x, test_y, classes)
        result.update(test_n=len(test_y), baseline_test=float(np.mean(test_y == majority)))
    if job == "moons":
        # Grid covers the observations, with a fixed margin for the boundary figure.
        gx, gy = [np.linspace(x[:, i].min() - .1, x[:, i].max() + .1, 120) for i in range(2)]
        grid = np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 2).astype(dtype)
        pred = engine.predict(grid)[0].argmax(axis=1).reshape(len(gy), len(gx))
        np.savez_compressed(dest / "boundary.npz", gx=gx, gy=gy, predicted_class=pred, points=test_x, labels=test_y)
    result.update(process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  run_wall_seconds=perf_counter()-start)
    dump(dest / "results.json", result)
    print(job, "steps", step, "train loss", round(training["loss"], 6), "val acc", round(valid["accuracy"], 5),
          "test acc", result.get("test", {}).get("accuracy"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["moons", "digits-linear", "digits-mlp", "pair-gradient", "pair-torch",
                                       *["study-" + key for key in PROTOCOL["optimizers"]]])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    run(args.job, args.output, args.cache)
