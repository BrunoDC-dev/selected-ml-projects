# Selected machine learning projects

**Bruno De Cruz** · Universidad de San Andrés, Argentina

Three experiments in signal processing, computer vision and reinforcement learning. Each project starts with a question you can investigate in a few lines of Python.

| Question | Read the project | Open the implementation |
| --- | --- | --- |
| Can vibration distinguish two short blade cuts from one long cut? | [Propeller damage](propeller/) | [Dual CNN](propeller/model.py) · [Training loop](propeller/train.py) |
| Which moments identify a sign, and what changes when the output is a sentence? | [Argentine Sign Language](sign_language/) | [CNN, BiGRU and attention](sign_language/classifier.py) · [Translation example](sign_language/translation.py) |
| How much height can a simulated drone recover after a rotor fails? | [Rotor failure](flight/) | [Causal Transformer](flight/transformer.py) · [Assistance selector](flight/selector.py) · [Evaluation](flight/metrics.py) |

## Run the examples

The examples run on CPU with synthetic inputs. They exercise the networks, one training epoch and a simulated control decision. No data downloads, credentials, trained weights or hardware are required.

From the repository root, use Python 3.11 in a clean environment. These commands install the CPU build on Linux.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -v
```

On macOS, skip the separate CPU wheel command and install the requirements directly. After installation, the examples and tests run offline.

## What you can verify

- Change the two blade cuts in [the propeller demo](propeller/demo.py) and trace both inputs to a pair of estimates.
- Change a future token in [the language tests](tests/test_sign_language.py) and check which predictions can change.
- Remove a flight from one variant in [the evaluation tests](tests/test_flight.py) and see how it changes the comparison for every variant.

The project notes distinguish original team code from new examples. The reported results come from the original experiments. The synthetic runs check the computation and cannot reproduce the historical performance figures.

## Contributors

**Bruno De Cruz and Joaquín Cadeiras** worked on propeller damage. **Andrés Bravo, Bruno De Cruz and Joaquín Cadeiras** worked on Argentine Sign Language and rotor failure. Each project describes my role, credits prior work and links to its visual explanation.

This selection includes source code and tests for review. Original datasets, experiment logs, trained models, third-party implementations and course materials are excluded.
