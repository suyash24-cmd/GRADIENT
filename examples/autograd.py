"""Differentiate a shared subexpression, then check its derivative numerically."""

import numpy as np

from gradient import Tensor, gradcheck, no_grad


def objective(x):
    square = x * x
    return square * square + square


def main():
    x = Tensor(3.0, dtype=np.float64, requires_grad=True)
    loss = objective(x)
    loss.backward(retain_graph=True)
    print(f"loss = {loss.item()}, gradient = {x.grad.item()}")
    loss.backward()
    print(f"accumulated gradient = {x.grad.item()}")
    with no_grad():
        assert objective(x).item() == 90.0
    assert gradcheck(objective, [x.numpy()])


if __name__ == "__main__":
    main()
