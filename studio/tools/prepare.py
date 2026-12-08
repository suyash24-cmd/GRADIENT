"""Assemble the release assets offline from the accepted experiment records."""
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from gradient import Tensor, checkpoint, data, nn, no_grad, optim

from studio.training import Config, Lab, network

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "studio/assets"
P5 = ROOT / "artifacts/phase5"
P7 = ROOT / "artifacts/phase7/results"

def read(path):
    return json.loads(path.read_text())

def dump(name, obj):
    (ASSETS / name).write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False)+"\n")

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def prepare_digits():
    sys.path.insert(0, str(ROOT / "experiments/phase5"))
    from datasets import digits, HASHES, split_indices
    assert (P5/"cache/uci.zip").is_file()
    x, y = digits(P5/"cache", "optdigits.tra")
    _, split, init, order = [np.random.default_rng(s) for s in np.random.SeedSequence(3500).spawn(4)]
    ids = split_indices(y, split, .1)
    trained = network([64, 64, 10], init)
    opt = optim.Adam(trained.parameters(), lr=.001)
    source = ROOT/"artifacts/phase6/results/digits-epoch-1.npz"
    state = checkpoint.load(source, trained, optimizer=opt)
    assert (state["next_epoch"], state["data_fingerprint"], state["split_id"], state["config_id"]) == (
        2, HASHES["optdigits.tra"], sha256(ids["train"].tobytes()).hexdigest(), "digits-64-64-10-adam-001")
    order.bit_generator.state = state["rng_states"]["order"]
    historical = list(csv.DictReader((P5/"results/digits-mlp/history.csv").open()))
    for epoch in range(2, 31):
        epoch_order = sha256()
        for rows, labels in data.batches(ids["train"], y[ids["train"]], batch_size=64, shuffle=True, rng=order):
            epoch_order.update(rows.tobytes())
            opt.zero_grad()
            loss = nn.functional.cross_entropy(trained(Tensor(x[rows])), labels)
            loss.backward()
            opt.step()
        assert epoch_order.hexdigest() == historical[epoch]["order_sha256"]
    with no_grad():
        rows = ids["validation"]
        logits = trained(Tensor(x[rows]))
        acc = float((logits.numpy().argmax(1) == y[rows]).mean())
        loss = nn.functional.cross_entropy(logits, y[rows]).item()
    assert acc == float(historical[30]["val_accuracy"])
    np.testing.assert_allclose(loss, float(historical[30]["val_loss"]), atol=2e-6, rtol=0)
    opt.zero_grad()
    path = ASSETS/"digits.npz"
    checkpoint.save(path, trained)
    samples = []
    for cls in range(10):
        i = int(rows[y[rows] == cls][0])
        samples.append(dict(label=cls, training_file_row=i, pixels=np.rint(x[i]*16).astype(int).tolist()))
    dump("digits.json", dict(samples=samples, source="UCI Optical Recognition of Handwritten Digits",
         source_training_sha256=HASHES["optdigits.tra"], source_checkpoint_sha256=digest(source),
         weights_sha256=digest(path), protocol="Phase 5 digits MLP", seed=3500, epochs=30,
         matched_epoch_orders=29, validation_accuracy=acc, validation_loss=loss,
         historical_test_accuracy=read(P5/"results/digits-mlp/results.json")["test"]["accuracy"]))
    print("Digits weights", digest(path), "validation", acc, loss)

def history():
    studies = []
    sources = {}
    for key in ("sgd", "momentum", "adam", "adamw"):
        base = P5/"results"/("study-"+key)
        hist = list(csv.DictReader((base/"history.csv").open()))
        result = read(base/"results.json")
        conf = read(base/"config.json")
        studies.append(dict(name=key, lr=conf["optimizer"]["lr"], config=conf["optimizer"],
            seconds=result["training_seconds"], accuracy=result["final_validation"]["accuracy"],
            history=[{k:float(row[k]) for k in ("epoch","train_loss","val_loss","val_accuracy")} for row in hist]))
        for file in ("results.json","config.json","history.csv"):
            sources[str((base/file).relative_to(ROOT))] = digest(base/file)
    dump("optimizers.json",dict(runs=studies,sources=sources))
    def table(name):
        p = P7/name
        sources[str(p.relative_to(ROOT))] = digest(p)
        return list(csv.DictReader(p.open()))
    sources = {}
    timing = [r for r in table("timing-summary.csv")
              if (r["group"], r["backend"]) in (("pair","a7"),("pair","a8"),("timing","numpy"),("timing","torch"))]
    traces = {}
    for backend in ("a7","a8","torch"):
        records=[]
        for path in sorted(P7.glob(f"memory-{backend}-1000-*.json")):
            records.append(read(path)["data"]["trace"])
            sources[str(path.relative_to(ROOT))]=digest(path)
        arr=np.array(records)
        assert arr.shape[0]==5
        traces[backend]=np.column_stack([arr[0,:,0],np.median(arr[:,:,1],axis=0)/2**20]).tolist()
    dump("benchmarks.json", dict(timing=timing,allocation=table("matmul-memory.csv"),
         memory=table("memory-summary.csv"),traces=traces,sources=sources))

def reference():
    c = Config()
    lab = Lab({})
    lab.configure(c, True)
    lab.thread.join()
    state = lab.snapshot()
    assert state["status"] == "complete" and state["history"][-1]["loss"] < state["history"][0]["loss"]
    state["status"] = "recorded"
    dump("reference.json", state)
    print("Training reference", asdict(c), state["history"][-1], "active seconds",state["seconds"])

if __name__ == "__main__":
    for name in sys.argv[1:] or ["digits","history","reference"]:
        {"digits":prepare_digits,"history":history,"reference":reference}[name]()
    files = ["benchmarks.json","digits.json","digits.npz","optimizers.json","reference.json","UCI-SOURCE.txt"]
    (ASSETS/"SHA256SUMS").write_text("".join(f"{digest(ASSETS/name)}  {name}\n" for name in files))
