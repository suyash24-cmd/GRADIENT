# GRADIENT Studio

Run a small classifier on your CPU, inspect its decision surface and gradients, and compare your observations with measured framework results.

```sh
./studio/run
```

Open **http://127.0.0.1:8765**. The launcher uses the repository’s Python environment if present and limits BLAS/OpenMP to one thread. Select another port with `./studio/run --port 8770`. Ctrl-C stops the server and joins the training worker.

![Training lab on a desktop](screenshots/training-lab.png)

## First session

1. Open **Training lab**. The initial **Reference run** is a saved 50-epoch experiment. Click **Start training** to fit fresh weights with its settings. Watch the completed-epoch losses, minibatch counter and decision surface. Pause and resume a longer run. Stop preserves the latest published measurements.
2. Choose **XOR**, change the hidden-layer width and select **Momentum**. Edits initialize a deterministic preview. The architecture diagram shows the logits, ReLU hidden layers, batch dimensions and parameter counts. Each layer displays up to five representative nodes. **Reset** restores epoch zero for the selected configuration. **Load reference** restores the recorded experiment.
3. Open **Digit lab**, select a validation example, then clear it and draw. Use **Run inference** to see ten probabilities from the GRADIENT model. The grid accepts pointer input and keyboard toggles with Space or Enter. Pixels range from 0 to 16; inference divides them by 16.
4. In **Graph explorer**, select the shared-scalar example and follow both edges out of the parameter. Zoom and drag to inspect larger graphs. The chart uses GRADIENT's actual SVG output. Notes beneath it explain the chosen fixture.
5. Use **Optimizer lab** to switch between recorded training and validation curves. **Benchmarks** includes a selectable inference workload, complete Adam step throughput, packed matmul results, quartiles and the 1,000-step memory trace. Both views read the approved historical records.

## Interpreting a live run

The two-feature datasets each contain 480 seeded samples, with 384 training and 96 validation examples. Generation, splitting, initialization and minibatch shuffling have independent RNG streams. Each update uses GRADIENT Linear/ReLU layers, class-last cross-entropy, reverse-mode differentiation, and a GRADIENT optimizer. The training clock measures time inside minibatch updates and excludes pauses, model evaluation and browser rendering.

Loss and accuracy are full-split evaluations after completed epochs. The minibatch counter can advance ahead of them. The plot evaluates a 64×64 grid under `no_grad`. The solid line is the interpolated 50% class-1 contour. The grid stores probabilities rounded to 8 bits for display. Circles and squares represent the two original class labels. Dataset changes, live metrics and the final boundary all come from the local model.

| Setting | Bounds |
|---|---|
| Hidden layers and width | 0–3 layers, width 2–64 |
| Batch size and epochs | 8–128 examples, 1–200 epochs |
| Learning rate and noise | 0.00001–0.5, Gaussian noise standard deviation 0–0.5 |
| Seed | Unsigned 32-bit integer |
| Optimizers | SGD, Momentum (0.9), Adam, AdamW (weight decay 0.01). Both Adam variants use β₁=0.9, β₂=0.999 and ε=1e−8. |

One worker is shared across local tabs. Configurations and snapshots stay in memory. Controls take effect between minibatches. The worker retains at most 201 epoch records and a single display grid. Graph export caches the three trusted SVG strings. The digit model is loaded from the bundled checksummed, weight-only checkpoint.

## Digit model and historical data

The digit MLP uses the Phase 5 protocol and seed 3500. The first epoch came from the accepted Phase 6 checkpoint. Epochs 2–30 used only the official training file, the original stratified split, float32, Adam at 0.001 and batch size 64. The package contains the first validation example of each class by source row. Studio’s final validation accuracy was **97.92%**. **95.27%** is the Phase 5 historical writer-separated test result. A hand-drawn digit can fall outside that distribution. [Model provenance and examples](assets/digits.json) · [UCI dataset attribution and CC BY 4.0 license](assets/UCI-SOURCE.txt)

The optimizer and benchmark JSON contain hashes of their original records. Timing reproduction was unnecessary for this release. The archive includes the inputs used to verify those projections. [Phase 8 evidence](../docs/phase8-verification.md)

## Installation and boundaries

The browser uses local ES modules, CSS, Canvas and SVG. Serving the app requires the approved Python 3.14 environment and NumPy 2.5.5. On a fresh offline machine, prepare a wheelhouse containing NumPy for that Python and platform, extract the source archive, then run the following from its root.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links /path/to/wheelhouse .
./studio/run
```

Studio binds to IPv4 loopback. The HTTP server accepts a fixed route list, checks the local Host header, and requires a matching Origin for JSON POST requests. Request bodies are capped at 4 KiB. This is a single-user tool. Other processes running as the user can access the local port and the same training session. Run it directly on the trusted machine. The optional browser verification uses Node and Chrome; serving and training use only Python, NumPy and GRADIENT.

## Verification

```sh
.venv/bin/python -m pytest -q studio/tests
.venv/bin/python -m studio.tools.verify_records
bash studio/tools/verify.sh
```

The last command runs tests, opens a fresh loopback server, drives a real headless Chrome, captures screenshots and shuts down. The historical record verifier needs the archived review inputs. To regenerate assets deliberately, run `OPENBLAS_NUM_THREADS=1 .venv/bin/python -m studio.tools.prepare digits history reference`. The reference training time reflects the new execution.

[Digit lab](screenshots/digit-lab.png) · [Graph explorer](screenshots/graph-explorer.png) · [Optimizer lab](screenshots/optimizer-lab.png) · [Benchmarks](screenshots/benchmarks.png) · [Mobile training lab](screenshots/training-mobile.png)
