import numpy as np
import pytest

from gradient import Tensor, checkpoint, data, nn, no_grad, optim


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("method", ["SGD", "Momentum", "Adam", "AdamW"])
def test_three_epochs_exact_after_epoch_one(tmp_path, method, dtype):
    def build(seed):
        rng = np.random.default_rng(seed)
        shared = nn.Linear(3, 3, rng=rng, dtype=dtype)
        model = nn.Sequential(shared, nn.ReLU(), shared, nn.Linear(3, 2, rng=rng, dtype=dtype))
        opt = (optim.SGD(model.parameters(), lr=.025, momentum=.8 if method == "Momentum" else 0)
               if method in ("SGD", "Momentum") else getattr(optim, method)(model.parameters(), lr=.007))
        return model, opt

    features = np.random.default_rng(950).normal(size=(19, 3)).astype(dtype)
    labels = np.arange(19) % 2
    def epoch(model, opt, rng):
        trace = []
        for ids, y in data.batches(np.arange(19), labels, batch_size=4, rng=rng, shuffle=True):
            opt.zero_grad()
            scores = model(Tensor(features[ids]))
            loss = nn.functional.cross_entropy(scores, y)
            trace.append((ids.tobytes(), scores.numpy().tobytes(), loss.numpy().tobytes()))
            loss.backward()
            opt.step()
        opt.zero_grad()
        return trace

    base, opt = build(29)
    order = np.random.default_rng(5)
    expected = [epoch(base, opt, order) for _ in range(3)]
    partial, old_opt = build(29)
    old_rng = np.random.default_rng(5)
    assert epoch(partial, old_opt, old_rng) == expected[0]
    state = dict(next_epoch=2, data_fingerprint="fixture-950", split_id="all-19", config_id=method,
                 rng_states={"shuffle": old_rng.bit_generator.state})
    path = tmp_path/"epoch-1.npz"
    checkpoint.save(path, partial, optimizer=old_opt, run_state=state)
    new, new_opt = build(831)
    params = list(new.parameters())
    restored = checkpoint.load(path, new, optimizer=new_opt)
    rng = np.random.default_rng(0)
    rng.bit_generator.state = restored["rng_states"]["shuffle"]
    assert restored == state and list(new.parameters()) == params and getattr(new,"0") is getattr(new,"2")
    for e in range(restored["next_epoch"], 4):
        assert epoch(new, new_opt, rng) == expected[e-1]
    assert order.bit_generator.state == rng.bit_generator.state
    np.testing.assert_array_equal(order.permutation(19), rng.permutation(19))
    for a, b in zip(base.parameters(), new.parameters(), strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape and a.numpy().tobytes() == b.numpy().tobytes()
        sa, sb = opt.state.get(a, {}), new_opt.state.get(b, {})
        assert sa.keys() == sb.keys()
        for k in sa:
            if k == "step":
                assert sa[k] == sb[k] == 15
            else:
                np.testing.assert_array_equal(sa[k], sb[k], strict=True)
                assert sa[k].tobytes() == sb[k].tobytes()
    with no_grad():
        assert base(Tensor(features)).numpy().tobytes() == new(Tensor(features)).numpy().tobytes()
