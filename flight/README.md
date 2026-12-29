# When a rotor fails

**Andrés Bravo, Bruno De Cruz and Joaquín Cadeiras** · Universidad de San Andrés · Simulation study

[Visual explanation](https://bruno-de-cruz.vercel.app/vuelo.html?lang=en#arquitectura) · [Transformer](transformer.py) · [Alarm](alarm.py) · [Selector](selector.py) · [Evaluation](metrics.py)

A drone at the same height can be falling or already recovering. We asked whether a short history of motion could improve a fixed controller, then tested when a second policy should assist.

## What changed in simulation?

We compared seven variants on the same 1,371 simulated flights with a fault. For **976** of those flights, all seven variants had five full seconds of measurements after the fault. For each run, we subtracted the lowest altitude in that window from the altitude at fault onset. We then averaged the drops over the shared set.

| Selected variant | Mean maximum drop, 976 matched flights | Missions completed, 1,371 faulted flights |
| --- | ---: | ---: |
| Chen baseline | 54.8 cm | 993 |
| Baseline + Transformer correction | 46.5 cm | 1,080 |
| Correction + alarm, selector and SAC assistance | 44.6 cm | 1,111 |

The two columns answer different questions. A run that ends early may never provide a full measurement window. Counting it as zero loss would bias the comparison. These are simulation results. We make no claim about physical flight performance.

## Follow a control decision

```mermaid
flowchart TD
    A["Four baseline commands"] --> B["Proportional correction"]
    H["Four readings over 200 ms"] --> T["Causal Transformer + PPO actor"]
    T --> B
    B --> M["Distribute available thrust"]
    Q["Q table · 400 states"] -->|alarm| S["Selector or 300 ms fallback"]
    S -->|enable| U["SAC actor · one scalar"]
    U --> R["0–3 N extra in total"]
    R --> M
    M --> O["Four simulated motor commands"]
```

1. **Continuous correction.** [The encoder](transformer.py) reads 21 signals at four points over 200 ms. Each reading occupies two slots in the input buffer. One representative from each pair enters the network. It projects 21 values to 32, adds sinusoidal positions and applies a causal two-head attention block. The last state feeds a policy trained with PPO. Every 20 ms its scalar action adjusts all four baseline commands proportionally, subject to saturation.
2. **Activation.** [A learned table](alarm.py) checks whether to raise an alarm every 10 ms. Ties mean wait. After the alarm, [the selector](selector.py) reads 15 signals and elapsed time every 20 ms. It compares acting now with waiting. A fallback activates assistance at the first available decision at or beyond 300 ms if the flight continues.
3. **Assistance.** [The SAC actor](actors.py) reads 16 values every 60 ms. The scalar action modifies a vertical correction. [Allocation](thrust.py) shares up to three extra newtons across motors with headroom, while each motor stays within 0–6 N.

## Try the experiment

```sh
python -m flight.demo
python -m unittest tests.test_flight -v
```

The example supplies artificial baseline commands, an illustrative Q update and a selector with a known trigger. Change the final available decision in the [tests](../tests/test_flight.py) to check whether the fallback can still fire. [The metric functions](metrics.py) demonstrate matching across variants and measuring a complete five-second window. The original trajectories, simulator and trained policies are excluded.

## Contributions and sources

I integrated the reference controller in our simulator and compared correction networks. Andrés, Joaquín and I tested recovery across four maneuvers. Our original window sampling, Transformer, Q-table operations, selector and thrust redistribution appear here with isolated dependencies and English documentation. The Transformer now inherits directly from PyTorch's `nn.Module`. The deterministic actor wrappers and metric helpers were written for this review. The project used Stable-Baselines3 for training.

See [Chen et al.](https://arxiv.org/abs/2503.02649v1) and [the upstream controller](https://github.com/HITSZcjh/uav_ftc). The original study kept that controller fixed. This demonstration accepts four numbers in its place and contains no hardware interface.
