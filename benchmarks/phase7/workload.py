"""Deterministic inputs and equivalent CPU workloads; imported only in a worker."""
from contextlib import nullcontext

import numpy as np

SEED = 3500
CASES = {"add": ((32, 64), (64,)), "multiply_sum": ((2, 1, 32, 64), (1, 8, 1, 64)),
         "chain": ((16,), ()), "mm64": ((64, 64), (64, 64)), "mm256": ((256, 256), (256, 256)),
         "asym": ((2, 1, 3, 5), (4, 5, 2)), "large": ((16, 1, 32, 128), (16, 128, 64))}


def cases():
    for dtype in ("float32", "float64"):
        for name in ("add", "multiply_sum", "chain", "mm64", "mm256", "asym"):
            yield name, dtype
            if name.startswith("mm") or name == "asym":
                yield name + "T", dtype
    yield "large", "float32"
    for b in (1, 32, 128):
        yield f"mlp{b}", "float32"


class Work:
    def __init__(self, backend, name, dtype, *, inputs_only=False):
        self.backend, self.name = backend, name
        self.is_mlp = name.startswith("mlp")
        self.is_mm = name.startswith(("mm", "asym", "large"))
        self.batch = int(name[3:]) if self.is_mlp else None
        self.dtype = np.dtype(dtype)
        rng = np.random.default_rng(SEED)
        if backend == "torch":
            import torch
            self.torch = torch
        elif backend == "gradient":
            import gradient
            self.gr = gradient
        if self.is_mlp:
            x = rng.normal(size=(self.batch, 64)).astype(dtype)
            labels = rng.integers(10, size=self.batch, dtype=np.int64)
            self.x = self.tensor(x, False)
            self.labels = self.torch.from_numpy(labels) if backend == "torch" else labels
            self.arrays = (x, labels)
            if inputs_only:
                return
            weights = [rng.normal(scale=scale, size=shape).astype(dtype) for shape,scale in
                       [((64,64), .12), ((64,), .025), ((10,64), .12), ((10,), .025)]]
            if backend == "gradient":
                nn = self.gr.nn
                self.model = nn.Sequential(nn.Linear(64,64,rng=rng), nn.ReLU(), nn.Linear(64,10,rng=rng))
                self.model.load_state_dict(dict(zip(self.model.state_dict(), weights, strict=True)))
                self.params = list(self.model.parameters())
            elif backend == "torch":
                t = self.torch
                self.model = t.nn.Sequential(t.nn.Linear(64,64), t.nn.ReLU(), t.nn.Linear(64,10))
                with t.no_grad():
                    for p,w in zip(self.model.parameters(), weights, strict=True):
                        p.copy_(t.from_numpy(w))
                self.params = list(self.model.parameters())
            else:
                self.params = weights
        else:
            a,b = [rng.uniform(.2, .9, size=s).astype(dtype) for s in CASES[name.removesuffix("T")]]
            if name.endswith("T"):
                a,b = [v.swapaxes(-1,-2).copy(order="C").swapaxes(-1,-2) for v in (a,b)]
            self.arrays = a,b
            self.a, self.b = [self.tensor(v, True) for v in (a,b)]
            self.params = [self.a, self.b]
            if self.is_mm:
                shape = np.broadcast_shapes(a.shape[:-2], b.shape[:-2]) + (a.shape[-2], b.shape[-1])
            else:
                shape = () if name == "multiply_sum" else a.shape
            seed = rng.uniform(.25, 1., size=shape).astype(dtype)
            self.seed = self.torch.from_numpy(seed) if backend == "torch" else seed

    def tensor(self, v, tracked):
        if self.backend == "gradient":
            return self.gr.Tensor(v, requires_grad=tracked)
        if self.backend == "torch":
            return self.torch.from_numpy(v).requires_grad_(tracked)
        return v

    def inference(self):
        if self.backend == "gradient":
            return self.gr.no_grad()
        return self.torch.no_grad() if self.backend == "torch" else nullcontext()

    def forward(self):
        if self.is_mlp:
            if self.backend != "numpy":
                return self.model(self.x)
            w,b,v,c = self.params
            return np.maximum(self.x @ w.T + b, 0) @ v.T + c
        if self.is_mm:
            return self.a @ self.b
        if self.name == "add":
            return self.a + self.b
        if self.name == "multiply_sum":
            return (self.a * self.b).sum()
        z = self.a
        for _ in range(8):
            z = z * self.b + self.a
        return z

    def objective(self, out):
        if not self.is_mlp:
            return out
        if self.backend == "gradient":
            return self.gr.nn.functional.cross_entropy(out, self.labels)
        return self.torch.nn.functional.cross_entropy(out, self.labels)

    def backward(self, out):
        if self.is_mlp:
            out.backward()
        else:
            out.backward(self.seed)

    def clear(self):
        for p in self.params:
            if self.backend == "gradient":
                p.zero_grad()
            else:
                p.grad = None

    def optimizer(self):
        if self.backend == "gradient":
            self.opt = self.gr.optim.Adam(self.params, lr=.001)
        else:
            self.opt = self.torch.optim.Adam(self.params, lr=.001, foreach=False, fused=False)

    def step(self):
        self.opt.zero_grad()
        self.objective(self.forward()).backward()
        self.opt.step()

    def export(self, x):
        if self.backend == "torch":
            return x.detach().numpy()
        if self.backend == "gradient":
            return x.numpy()
        return x

    def observed(self):
        out = self.forward()
        result = {"forward": self.export(out)}
        if self.backend != "numpy":
            self.clear()
            obj = self.objective(out)
            self.backward(obj)
            if self.is_mlp:
                result["loss"] = self.export(obj)
            for i,p in enumerate(self.params):
                result[f"grad{i}"] = p.grad if self.backend == "gradient" else p.grad.numpy()
        return result
