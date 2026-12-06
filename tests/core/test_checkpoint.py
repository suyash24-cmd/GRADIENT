import json
from zipfile import ZipFile

import numpy as np
import pytest

from gradient import Parameter, Tensor, checkpoint, nn, optim
from gradient import _checkpoint_io as io


def model(seed=1):
    layer = nn.Linear(2, 2, rng=np.random.default_rng(seed))
    return nn.Sequential(layer, layer)


def run_state(rng=None):
    rng = np.random.default_rng(11) if rng is None else rng
    return dict(next_epoch=2, data_fingerprint="toy-fixture", split_id="train", config_id="v1",
                rng_states={"order": rng.bit_generator.state})


def modify(path, changes):
    with np.load(path, allow_pickle=False) as z:
        arrays = dict(z)
    manifest = json.loads(arrays.pop("manifest").tobytes())
    changes(manifest, arrays)
    arrays.setdefault("manifest", np.frombuffer(json.dumps(manifest).encode(), np.uint8))
    np.savez(path, allow_pickle=False, **arrays)


def test_weight_only_preserves_identity_predictions_and_ties(tmp_path):
    src, dst = model(), model(2)
    a = Tensor([[1., 3.]])
    p = next(dst.parameters())
    old = dst(a).sum()
    old.backward(retain_graph=True)
    path = tmp_path/"weights.any"
    src(a).sum().backward()
    checkpoint.save(path, src)
    assert checkpoint.load(path, dst) is None
    np.testing.assert_array_equal(dst(a).numpy(), src(a).numpy(), strict=True)
    assert next(dst.parameters()) is p and getattr(dst, "0") is getattr(dst, "1")
    assert all(q.version == 1 and q.grad is None for q in dst.parameters())
    with pytest.raises(RuntimeError, match="stale"):
        old.backward()
    with pytest.raises(ValueError):
        checkpoint.load(path, dst, optimizer=optim.Adam(dst.parameters()))


def test_atomically_replace_and_clean_failed_write(tmp_path, monkeypatch):
    path = tmp_path / "model"
    a = model()
    checkpoint.save(path, a)
    original = path.read_bytes()
    def fail(*args, **kwargs):
        raise OSError("simulated failure")
    for obj, func in [(io.os, "replace"), (io.os, "fsync"), (io.np, "savez")]:
        with monkeypatch.context() as patch:
            patch.setattr(obj, func, fail)
            with pytest.raises(OSError):
                checkpoint.save(path, model(77))
        assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]
    checkpoint.save(path, model(77))
    assert path.read_bytes() != original
    checkpoint.load(path, a)


def test_shared_module_vs_distinct_modules_tied_at_parameters(tmp_path):
    a = nn.Module()
    p = Parameter(np.array([3.]))
    child = nn.Module()
    child.register_parameter("w", p)
    a.add_module("left", child)
    a.add_module("right", child)
    dest = nn.Module()
    for name in ("left", "right"):
        c = nn.Module()
        c.register_parameter("w", p)
        dest.add_module(name, c)
    path = tmp_path/"tied"
    checkpoint.save(path, a)
    with pytest.raises(ValueError, match="topology"):
        checkpoint.load(path, dest)
    assert p.version == 0


def test_alias_change_below_shared_ancestor(tmp_path):
    def build(tie):
        leaf = nn.Module()
        p, q = Parameter(1), Parameter(1)
        for name, v in [("a", p), ("b", q), ("alias", p if tie else q)]:
            leaf.register_parameter(name, v)
        return nn.Sequential(nn.Sequential(leaf, leaf), leaf)
    path = tmp_path/"nested"
    checkpoint.save(path, build(True))
    with pytest.raises(ValueError, match="topology"):
        checkpoint.load(path, build(False))


def test_training_save_conditions_and_lazy_state(tmp_path):
    a = model()
    p, q = a.parameters()
    opt = optim.Adam([q])
    path = tmp_path/"subset"
    for kw in [dict(optimizer=opt), dict(run_state=run_state()),
               dict(optimizer=optim.SGD([Parameter(2)], lr=.1), run_state=run_state())]:
        with pytest.raises(ValueError):
            checkpoint.save(path, a, **kw)
    p._set_grad(np.zeros(p.shape, p.dtype))
    with pytest.raises(ValueError, match="cleared"):
        checkpoint.save(path, a, optimizer=opt, run_state=run_state())
    p.zero_grad()
    checkpoint.save(path, a, optimizer=opt, run_state=run_state())
    q._set_grad(np.ones(q.shape, q.dtype))
    opt.step()
    assert opt.state
    assert checkpoint.load(path, a, optimizer=opt)["next_epoch"] == 2
    assert not opt.state and q.grad is None
    assert checkpoint.load(path, a)["split_id"] == "train"


@pytest.mark.parametrize("other", ["type", "lr", "betas", "eps", "decay", "members"])
def test_incompatible_optimizer(tmp_path, other):
    a = model()
    ps = list(a.parameters())
    path = tmp_path/"a"
    checkpoint.save(path, a, optimizer=optim.AdamW(ps), run_state=run_state())
    kw = {"lr": .4} if other == "lr" else {"betas": (.8,.8)} if other == "betas" else {}
    if other == "eps":
        kw["eps"] = .02
    if other == "decay":
        kw["weight_decay"] = .03
    opt = (optim.Adam if other == "type" else optim.AdamW)(ps[:1] if other == "members" else ps, **kw)
    with pytest.raises(ValueError):
        checkpoint.load(path, a, optimizer=opt)
    assert all(p.version == 0 for p in ps)


@pytest.mark.parametrize("kind", ["PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"])
def test_rng_roundtrip_with_buffered_integer_draws(tmp_path, kind):
    rng = np.random.Generator(getattr(np.random, kind)(987))
    rng.integers(99, size=3, dtype=np.uint32)
    a = model()
    path = tmp_path/"rng.npz"
    r = run_state(rng)
    r["rng_states"]["aux"] = np.random.default_rng(56).bit_generator.state
    checkpoint.save(path, a, optimizer=optim.Adam(a.parameters()), run_state=r)
    out = checkpoint.load(path, a)
    assert out["rng_states"]["aux"] == r["rng_states"]["aux"]
    fresh = np.random.Generator(getattr(np.random, kind)(0))
    fresh.bit_generator.state = out["rng_states"]["order"]
    np.testing.assert_array_equal(rng.integers(99, size=900), fresh.integers(99, size=900))


@pytest.mark.parametrize("fault", ["version", "duplicate_json", "json", "utf8", "object", "duplicate_member",
                                   "truncated", "counter", "moment", "type", "shape", "aliases", "extra",
                                   "missing", "rng", "next_epoch", "fingerprint", "oversize", "nonfinite"])
def test_bad_load_preserves_model_optimizer_and_graph(tmp_path, fault, monkeypatch):
    a = model()
    ps = list(a.parameters())
    opt = optim.AdamW(ps)
    a(Tensor([2, 1])).sum().backward()
    opt.step()
    opt.zero_grad()
    path = tmp_path/"bad.npz"
    checkpoint.save(path, a, optimizer=opt, run_state=run_state())
    retained = a(Tensor([1, 3])).sum()
    retained.backward(retain_graph=True)
    before = [(p.numpy(), p.grad, p.version) for p in ps]
    buffers = opt.state
    def edit(m, arrays):
        if fault == "version":
            m["version"] = 2
        elif fault in ("json", "utf8", "duplicate_json"):
            raw = {"json": b"{", "utf8": b"\xff", "duplicate_json": b'{"version":7,'+json.dumps(m).encode()[1:]}[fault]
            arrays["manifest"] = np.frombuffer(raw, np.uint8)
        elif fault == "counter":
            next(iter(m["optimizer"]["state"].values()))["step"] = True
        elif fault == "moment":
            arrays["p0_exp_avg_sq"].fill(-1)
        elif fault in ("type", "shape", "nonfinite"):
            arrays["p1"] = {"type": arrays["p1"].astype(np.float64), "shape": np.zeros(0, np.float32),
                            "nonfinite": np.full_like(arrays["p1"], np.nan)}[fault]
        elif fault == "aliases":
            m["model"]["modules"][""]["members"].pop()
        elif fault == "extra":
            arrays["p999"] = arrays["p1"]
        elif fault == "missing":
            del arrays["p1_exp_avg"]
        elif fault == "rng":
            m["run_state"]["rng_states"]["order"]["has_uint32"] = 9
        elif fault == "next_epoch":
            m["run_state"]["next_epoch"] = -1
        elif fault == "fingerprint":
            m["run_state"]["data_fingerprint"] = ""
    if fault == "truncated":
        path.write_bytes(path.read_bytes()[:-11])
    elif fault == "duplicate_member":
        with ZipFile(path, "a") as z, pytest.warns(UserWarning, match="Duplicate"):
            z.writestr("manifest.npy", z.read("manifest.npy"))
    elif fault == "object":
        # Only the header is needed to exercise rejection of nonnumeric dtype.
        from io import BytesIO
        header = BytesIO()
        np.lib.format.write_array_header_1_0(header, dict(descr="|O", shape=ps[0].shape, fortran_order=False))
        other = tmp_path/"object"
        with ZipFile(path) as src, ZipFile(other, "w") as dst:
            for key in src.namelist():
                dst.writestr(key, header.getvalue() if key == "p1.npy" else src.read(key))
        other.replace(path)
    elif fault == "oversize":
        monkeypatch.setattr(io, "MAX_BYTES", path.stat().st_size-1)
    else:
        modify(path, edit)
    with pytest.raises((ValueError, TypeError)):
        checkpoint.load(path, a, optimizer=opt)
    for p, (w, g, v) in zip(ps, before):
        assert p.version == v
        np.testing.assert_array_equal(p.numpy(), w, strict=True)
        np.testing.assert_array_equal(p.grad, g, strict=True)
        for k, val in buffers[p].items():
            np.testing.assert_array_equal(opt.state[p][k], val)
    retained.backward()
    for p, (_, g, _) in zip(ps, before):
        np.testing.assert_array_equal(p.grad, 2*g)


def test_failure_during_commit_restores_original_storage_and_versions(tmp_path, monkeypatch):
    a = model()
    opt = optim.Adam(a.parameters())
    path = tmp_path/"commit"
    checkpoint.save(path, a, optimizer=opt, run_state=run_state())
    out = a(Tensor([1, 2])).sum()
    out.backward(retain_graph=True)
    original = [(p, p._data, p._grad, p.version) for p in a.parameters()]
    def fail():
        raise RuntimeError("simulated reset failure")
    monkeypatch.setattr(original[0][0], "zero_grad", fail)  # bias sorts before weight
    with pytest.raises(RuntimeError, match="simulated"):
        checkpoint.load(path, a, optimizer=opt)
    for p, storage, grad, v in original:
        assert p._data is storage and p._grad is grad and p.version == v
    out.backward()


@pytest.mark.parametrize("wrong", ["root-type", "parameter-shape", "parameter-dtype"])
def test_incompatible_model(tmp_path, wrong):
    a = model()
    path = tmp_path / "w"
    checkpoint.save(path, a)
    if wrong == "root-type":
        class Subsequence(nn.Sequential):
            pass
        layer = getattr(a, "0")
        dst = Subsequence(layer, layer)
    else:
        layer = nn.Linear(3 if wrong == "parameter-shape" else 2, 2, rng=np.random.default_rng(0),
                          dtype=np.float64 if wrong == "parameter-dtype" else np.float32)
        dst = nn.Sequential(layer, layer)
    with pytest.raises(ValueError, match="incompatible model"):
        checkpoint.load(path, dst)
    assert all(p.version == 0 for p in dst.parameters())


@pytest.mark.parametrize("limit", ["MAX_HEADER", "MAX_MEMBERS", "MAX_MANIFEST"])
def test_archive_budget_rejects_before_commit(tmp_path, monkeypatch, limit):
    a = model()
    path = tmp_path/"bounded"
    checkpoint.save(path, a)
    monkeypatch.setattr(io, limit, 1)
    with pytest.raises(ValueError):
        checkpoint.load(path, a)
    assert all(p.version == 0 for p in a.parameters())


def test_invalid_rng_position_is_rejected_before_save(tmp_path):
    state = run_state(np.random.Generator(np.random.MT19937(3)))
    state["rng_states"]["order"]["state"]["pos"] = 626
    a = model()
    path = tmp_path / "invalid"
    with pytest.raises(ValueError):
        checkpoint.save(path, a, optimizer=optim.Adam(a.parameters()), run_state=state)
    assert not path.exists()
