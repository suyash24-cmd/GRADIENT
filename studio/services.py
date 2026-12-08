"""Read-only, packaged evidence and inference. Clients never supply a file path."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from gradient import Parameter, Tensor, checkpoint, graph, nn, no_grad
from .training import network

ASSETS = Path(__file__).with_name("assets")

def asset(name):
    return json.loads((ASSETS / name).read_text())

class Digits:
    def __init__(self):
        self.info = asset("digits.json")
        self.model = network([64,64,10], np.random.default_rng(3500))
        path = ASSETS/"digits.npz"
        if sha256(path.read_bytes()).hexdigest() != self.info["weights_sha256"]:
            raise ValueError("Digit model checksum mismatch.")
        checkpoint.load(path, self.model)

    def infer(self, pixels):
        if (type(pixels) is not list or len(pixels) != 64 or
            any(type(p) is not int or not 0 <= p <= 16 for p in pixels)):
            raise ValueError("Supply exactly 64 integer pixels between 0 and 16.")
        with no_grad():
            logits = self.model(Tensor(np.asarray(pixels,np.float32).reshape(1,64)/16)).numpy()[0]
        z = np.exp(logits.astype(np.float64)-float(logits.max()))
        probs = z/z.sum()
        return dict(prediction=int(probs.argmax()), probabilities=probs.tolist())


@lru_cache(maxsize=3)
def diagram(name):
    # Each fixture is differentiated once, independently of the training worker.
    if name == "shared-scalar":
        x = Parameter(3.)
        a = x*x
        root = a*a+a
    elif name == "branched-tensor":
        v = Tensor([[1., 2.], [-1., .5]], requires_grad=True)
        h = v.relu()
        root = ((h + 1.) * (h - v)).sum()
    elif name == "mlp-loss":
        model = network([2,3,2], np.random.default_rng(3500))
        root = nn.functional.cross_entropy(model(Tensor([[0., 1.],[2., -1.]])), [0,1])
    else:
        raise KeyError(name)
    root.backward(retain_graph=True)
    return graph.to_svg(root)
