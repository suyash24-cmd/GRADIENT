import numpy as np
import pytest
import torch

from gradient import Parameter, optim


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("name", ["SGD", "Momentum", "Adam", "AdamW"])
def test_nonfused_cpu_parameter_and_state_trajectories(name, dtype):
    rng = np.random.default_rng(552)
    ps = [Parameter(rng.normal(size=s).astype(dtype)) for s in [(2, 3), (), (4,)]]
    ts = [torch.nn.Parameter(torch.tensor(p.numpy())) for p in ps]
    cls = "SGD" if name == "Momentum" else name
    kw = {"lr": .013}
    if name == "Momentum":
        kw["momentum"] = .7
    if cls.startswith("Adam"):
        kw.update(betas=(.6, .93), eps=1e-5)
    if cls == "AdamW":
        kw["weight_decay"] = .13
    local = getattr(optim, cls)([*ps, ps[0]], **kw)
    native = getattr(torch.optim, cls)(ts, foreach=False, fused=False, **kw)
    atol, rtol = (2e-5, 2e-4) if dtype == np.float32 else (1e-10, 1e-8)
    for t in range(9):
        local.zero_grad()
        native.zero_grad(set_to_none=True)
        for i, (p, q) in enumerate(zip(ps, ts)):
            if (i + t) % 4 == 0:
                continue
            g = np.asarray(rng.normal(size=p.shape), dtype=dtype)
            if (i + t) % 3 == 0:
                g.fill(0)
            p._set_grad(g)
            q.grad = torch.from_numpy(g.copy())
        local.step()
        native.step()
        for p, q in zip(ps, ts):
            values, refs = local.state.get(p, {}), native.state.get(q, {})
            assert values.keys() == refs.keys()
            for key, val in [("weight", p.numpy()), *values.items()]:
                other = q.detach().numpy() if key == "weight" else refs[key].numpy()
                if key == "step":
                    assert val == int(other)
                else:
                    assert val.shape == other.shape and val.dtype == other.dtype
                    np.testing.assert_allclose(val, other, atol=atol, rtol=rtol)
