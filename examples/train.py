"""Fit a binary classifier to four labeled points on CPU."""

import numpy as np

from gradient import Tensor, data, nn, no_grad, optim

x = np.array([[-2, -1], [-1, -2], [1, 2], [2, 1]], np.float32)
y = np.array([0, 0, 1, 1])
init, order = [np.random.default_rng(s) for s in np.random.SeedSequence(3500).spawn(2)]
model = nn.Linear(2, 2, rng=init)
optimizer = optim.SGD(model.parameters(), lr=.1, momentum=.5)
for epoch in range(10):
    for features, labels in data.batches(x, y, batch_size=3, shuffle=True, rng=order):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(Tensor(features)), labels)
        loss.backward()
        optimizer.step()

with no_grad():
    scores = model(Tensor(x))
    print("Final loss", nn.functional.cross_entropy(scores, y).item())
    print("Predictions", scores.numpy().argmax(axis=-1))
