"""Run against the installed GRADIENT wheel."""

import numpy as np

from gradient import Parameter, Tensor


def main():
    source = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    tensor = Tensor(source)
    source[0, 0] = 99.0
    print(f"Tensor {tensor.shape}, {tensor.dtype}, first value {tensor.numpy()[0, 0]}")
    bias = Parameter(0.5)
    print(f"Parameter {bias.item()}, tracked {bias.requires_grad}, version {bias.version}")


if __name__ == "__main__":
    main()
