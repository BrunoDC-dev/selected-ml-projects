# Recognizing a sign and translating a sentence

**Andrés Bravo, Bruno De Cruz and Joaquín Cadeiras** · Universidad de San Andrés

[Visual explanation](https://bruno-de-cruz.vercel.app/senas.html?lang=en#arquitectura) · [Classifier](classifier.py) · [Translation example](translation.py) · [Tests](../tests/test_sign_language.py)

A clip containing one sign has one label. A signed sentence can contain a variable number of signs and needs a sequence of words in Spanish. We studied those questions separately.

## Isolated signs · LSA64

Our team reported **93.6% validation accuracy** across 64 classes. A separate recorded run peaked at 93.85% at epoch 46. The headline figure comes from the team report. Both numbers describe classification on validation clips.

```mermaid
flowchart LR
    A["Two hands · 126 values per frame"] --> B["1D CNN · 64 → 128"]
    B --> C["Max pool · halve time"]
    C --> D["Two bidirectional GRU layers"]
    D --> E["256 features per step"]
    E --> F["Attention over time"]
    F --> G["256 → 64 → 64 scores"]
```

[Wrist normalization](landmarks.py) expresses 21 points per hand in three coordinates relative to the wrist. In [the classifier](classifier.py), convolutions read short movements while a bidirectional GRU sees both earlier and later frames. A learned scalar score for each time step becomes an attention weight. The weighted sum represents the whole clip. The model has **564,801 trainable parameters**.

## Sentences · LSA-T

The report describes temporal convolutions with a residual path, followed by a Transformer with two encoder layers, six decoder layers and eight heads. A clip contributes 1,086 coordinates per frame. The decoder receives the text prefix and predicts the next token. The team reported **26.8% token accuracy on validation** as a typical result across sentence experiments. Token accuracy cannot be compared directly with isolated-sign accuracy.

[The translation example](translation.py) is a new implementation of the reported design. Its residual stem, dropout and 32-token demo vocabulary are illustrative. The project also explored transfer from the isolated-sign encoder. That separate model and the original translation code and weights are excluded.

## Try the experiment

```sh
python -m sign_language.demo
python -m unittest tests.test_sign_language -v
```

The example prints one 64-class vector for an isolated clip and four distributions over a synthetic vocabulary for a text prefix. The tests check the effect of moving a hand, the attention weights and the decoder's causal mask. The examples use equal-length clips without padding. They contain no videos, human landmark records, transcripts or trained weights.

## Contributions and sources

I explored video durations and phrase frequencies with Andrés and Joaquín. Many sentences were rare. This made it difficult to learn how different people express the same idea. The isolated-sign network and normalization come from our team notebook. The example for sentences is based on our architecture description and credits J. Bratti's *KeypointsModel-LSA* (2025), the starting point cited in our report.

See the dataset maintainers for [LSA64](https://facundoq.github.io/datasets/lsa64/) and [LSA-T](https://github.com/midusi/LSA-T).
