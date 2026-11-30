"""Verify the external CPU oracle independently of the GRADIENT package."""

import platform

import numpy as np
import torch


def main():
    assert torch.version.cuda is None and torch.version.hip is None
    values = np.array([2.0, -3.0], dtype=np.float64)
    x = torch.from_numpy(values).requires_grad_()
    loss = x.square().sum()
    loss.backward()

    assert x.device.type == "cpu" and x.grad.dtype == torch.float64
    assert loss.item() == 13.0
    np.testing.assert_array_equal(x.grad.numpy(), [4.0, -6.0])
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, torch {torch.__version__}")
    print(f"{x.device} {x.dtype}, loss {loss.item()}, gradient {x.grad.tolist()}")


if __name__ == "__main__":
    main()
