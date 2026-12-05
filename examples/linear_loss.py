"""Differentiate a linear classifier for two observations."""

import numpy as np

from gradient import Parameter, Tensor
from gradient.nn.functional import cross_entropy


def main():
    features = Tensor([[1., 2.], [-1., 1.]])
    weights = Parameter([[0.5, -0.5], [0.25, 0.75]])
    bias = Parameter([0., 0.])
    logits = features @ weights + bias
    loss = cross_entropy(logits, np.array([0, 1]))
    loss.backward()
    print("logits", logits.numpy())
    print("mean cross-entropy", loss.item())
    print("weight gradient", weights.grad)
    print("bias gradient", bias.grad)
    assert np.isfinite(loss.item()) and weights.grad.shape == weights.shape


if __name__ == "__main__":
    main()
