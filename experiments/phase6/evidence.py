"""Produce Phase 6 SVGs and a three-epoch exact-resume demonstration on real digits."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np

from gradient import Parameter, Tensor, checkpoint, data, graph, nn, no_grad, optim

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase5"))
from datasets import HASHES, build_model, digits, split_indices


def diagrams(out):
    x = Parameter(3.)
    a = x*x
    scalar = a*a + a
    v = Tensor([[1., 2.], [-1., .5]], requires_grad=True)
    h = v.relu()
    branch = ((h + 1.) * (h - v)).sum()
    mlp = build_model([2, 3, 2], np.random.default_rng(3500), np.float32)
    loss = nn.functional.cross_entropy(mlp(Tensor([[0., 1.], [2., -1.]])), [0, 1])
    summary = {}
    for name, root in [("shared-scalar", scalar), ("branched-tensor", branch), ("mlp-loss", loss)]:
        root.backward(retain_graph=True)
        svg = graph.to_svg(root)
        xml = ET.fromstring(svg)
        (out/(name + ".svg")).write_text(svg + "\n")
        groups = xml.findall("{http://www.w3.org/2000/svg}g")
        summary[name] = {k: sum(g.get("class") == k for g in groups) for k in ("node", "edge")}
    return summary


def digit_resume(cache, out):
    x, y = digits(cache, "optdigits.tra")
    _, split, init_seed, order_seed = np.random.SeedSequence(3500).spawn(4)
    ids = split_indices(y, np.random.default_rng(split), .1)
    train_ids = ids["train"]
    val = Tensor(x[ids["validation"]])
    split_id = sha256(train_ids.tobytes()).hexdigest()

    def construct(seed):
        model = build_model([64, 64, 10], np.random.default_rng(seed), np.float32)
        return model, optim.Adam(model.parameters(), lr=.001)

    def epoch(model, optimizer, rng):
        indices, losses = [], []
        for batch, labels in data.batches(train_ids, y[train_ids], batch_size=64, shuffle=True, rng=rng):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(Tensor(x[batch])), labels)
            loss.backward()
            optimizer.step()
            indices.append(batch)
            losses.append(loss.item())
        optimizer.zero_grad()
        with no_grad():
            predictions = model(val).numpy()
        return np.concatenate(indices), np.array(losses), predictions

    def identical(a, b):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()

    ref, ref_opt = construct(init_seed)
    ref_rng = np.random.default_rng(order_seed)
    expected = [epoch(ref, ref_opt, ref_rng) for _ in range(3)]
    model, optimizer = construct(init_seed)
    order = np.random.default_rng(order_seed)
    observed = [epoch(model, optimizer, order)]
    path = out/"digits-epoch-1.npz"
    checkpoint.save(path, model, optimizer=optimizer, run_state={
        "next_epoch": 2, "data_fingerprint": HASHES["optdigits.tra"], "config_id": "digits-64-64-10-adam-001",
        "split_id": split_id, "rng_states": {"order": order.bit_generator.state}})
    model, optimizer = construct(11)
    restored = checkpoint.load(path, model, optimizer=optimizer)
    assert (restored["data_fingerprint"], restored["split_id"], restored["config_id"]) == (
        HASHES["optdigits.tra"], split_id, "digits-64-64-10-adam-001")
    new_rng = np.random.default_rng(17)
    new_rng.bit_generator.state = restored["rng_states"]["order"]
    for _ in range(restored["next_epoch"], 4):
        observed.append(epoch(model, optimizer, new_rng))
    summaries = []
    for i, (baseline, resumed) in enumerate(zip(expected, observed, strict=True), 1):
        for a, b in zip(baseline, resumed, strict=True):
            identical(a, b)
        batch_ids, losses, logits = resumed
        summaries.append({"epoch": i, "minibatch_count": len(losses), "losses": losses.tolist(),
                          "order_sha256": sha256(batch_ids.tobytes()).hexdigest(),
                          "validation_logits_sha256": sha256(logits.tobytes()).hexdigest(),
                          "validation_accuracy": np.mean(logits.argmax(axis=1) == y[ids["validation"]]).item()})
    assert new_rng.bit_generator.state == ref_rng.bit_generator.state
    identical(ref_rng.permutation(train_ids), new_rng.permutation(train_ids))
    steps, weights = {}, {}
    for (name, a), (other, b) in zip(ref.named_parameters(), model.named_parameters(), strict=True):
        assert name == other
        identical(a.numpy(), b.numpy())
        weights[name] = sha256(b.numpy().tobytes()).hexdigest()
        before, after = ref_opt.state[a], optimizer.state[b]
        assert before.keys() == after.keys()
        for k in before:
            if k == "step":
                assert before[k] == after[k] == 162
                steps[name] = after[k]
            else:
                identical(before[k], after[k])
    return {"training_rows": len(train_ids), "validation_rows": len(val.numpy()), "dtype": "float32",
            "data_sha256": restored["data_fingerprint"], "split_sha256": split_id,
            "next_epoch": restored["next_epoch"], "steps": steps, "weight_sha256": weights,
            "comparisons": "identical dtype, shape and bytes for weights, moments, order, losses and validation logits",
            "epochs": summaries, "rng_state_and_next_permutation_equal": True,
            "checkpoint_sha256": sha256(path.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {"graphs": diagrams(args.output), "digits": digit_resume(args.cache, args.output)}
    (args.output/"evidence.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Three digits epochs reproduced exactly.", summary["graphs"])
