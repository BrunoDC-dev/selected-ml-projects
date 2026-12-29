# How a damaged propeller vibrates

**Bruno De Cruz and Joaquín Cadeiras** · Universidad de San Andrés · Special poster mention at SCIAA 2025

[Visual explanation](https://bruno-de-cruz.vercel.app/anomalias.html?lang=en#arquitectura) · [Model](model.py) · [Training](train.py) · [Tests](../tests/test_propeller.py)

Cut 10 mm off each blade tip, or 20 mm off just one. Both propellers have lost the same amount of material. The uneven cut changes the balance. Can we infer both quantities from the way the propeller vibrates?

| Blade A | Blade B | Total loss | Absolute difference |
| ---: | ---: | ---: | ---: |
| 10 mm | 10 mm | 20 mm | 0 mm |
| 20 mm | 0 mm | 20 mm | 20 mm |
| 0 mm | 20 mm | 20 mm | 20 mm |

The two targets are invariant to swapping blades. Predicting them cannot identify which blade was shortened.

## Read one recording two ways

```mermaid
flowchart LR
    A["Flight segment"] --> T["6 channels × 256 samples"]
    A --> E["160 spectral features"]
    T --> C["1D CNN · 16 → 32 channels"]
    E --> S["2D CNN · 8 → 16 channels"]
    C --> P["Pool to 16 positions → 64"]
    S --> Q["Flatten 16 × 16 × 10 → 64"]
    P --> H["Join 128 features"]
    Q --> H
    H --> M["64 → 32 → 16 → 8"]
    M --> Y["Total and imbalance"]
```

The time branch can find short bursts. The spectral branch compares the distribution of energy. The [model](model.py) reshapes the flat spectral vector into a 16 × 10 grid in its incoming order. Its ten columns do not denote ten successive time windows.

In [`damage_model()`](model.py), both branches end in 64 features. The two-output configuration has **210,874 trainable parameters**. The [training loop](train.py) minimizes mean squared error and can restore the best validation weights. It checks that the labels match across the two inputs. Recordings with the same label can still differ, so pair windows by recording and sample position before training.

## Try the experiment

```sh
python -m propeller.demo
python -m unittest tests.test_propeller -v
```

[The demonstration](demo.py) generates synthetic signals from the example cuts, builds both views from the same row and runs one short training epoch. The output has shape `[6, 2]`. Inspect the gradients to see whether the loss reaches both convolutional branches. The synthetic spectrum illustrates the input contract. It does not reproduce flight preprocessing or estimate real-world error.

## Contributions and scope

Joaquín and I processed flight recordings, trained models and compared ways to combine the inputs. This selection preserves the original network and training logic. It adds English documentation, a two-target constructor, optimizer and shape checks, synthetic inputs and tests. The flight logs, processed tables and trained weights stay outside this repository.
